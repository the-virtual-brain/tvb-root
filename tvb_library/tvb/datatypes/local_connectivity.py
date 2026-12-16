# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#


import numpy
import scipy.sparse

from tvb.basic.neotraits.api import HasTraits, Attr, Float, narray_summary_info
from tvb.basic.readers import try_get_absolute_path, FileReader
from tvb.datatypes import equations, surfaces


class LocalConnectivity(HasTraits):
    """
    A sparse matrix for representing the local connectivity within the Cortex.
    """
    surface = Attr(field_type=surfaces.CorticalSurface, label="Surface")

    matrix = Attr(field_type=scipy.sparse.spmatrix, required=False)

    equation = Attr(
        field_type=equations.FiniteSupportEquation,
        label="Spatial",
        required=False,
        default=equations.Gaussian())

    cutoff = Float(
        label="Cutoff distance (mm)",
        default=40.0,
        doc="Distance at which to truncate the evaluation in mm.")

    # Temporary obj
    matrix_gdist = None

    def compute(self):
        """
        Compute current Matrix.
        """
        self.log.info("Mapping geodesic distance through the LocalConnectivity.")

        # Start with data being geodesic_distance_matrix, then map it through equation
        # Then replace original data with result...
        if not isinstance(self.matrix_gdist, scipy.sparse.csc_matrix):
            self.matrix_gdist = self.matrix_gdist.tocsc()
        if not self.matrix_gdist.has_canonical_format:
            self.matrix_gdist.sum_duplicates()
        evaluated = numpy.asarray(
            self.equation.evaluate(self.matrix_gdist.data), dtype=numpy.float64
        )
        if not evaluated.flags.writeable:
            evaluated = evaluated.copy()
        self.matrix_gdist.data = evaluated

        # Homogenise spatial discretisation effects across the surface
        nv = self.matrix_gdist.shape[0]
        data = self.matrix_gdist.data
        indices = self.matrix_gdist.indices
        pos_mask = data > 0.0
        neg_mask = data < 0.0
        pos_contrib = (
            numpy.bincount(indices[pos_mask], weights=data[pos_mask], minlength=nv)
            if numpy.any(pos_mask)
            else numpy.zeros(nv, dtype=numpy.float64)
        )
        neg_contrib = (
            numpy.bincount(indices[neg_mask], weights=data[neg_mask], minlength=nv)
            if numpy.any(neg_mask)
            else numpy.zeros(nv, dtype=numpy.float64)
        )
        pos_mean = pos_contrib.mean() if nv > 0 else 0.0
        neg_mean = neg_contrib.mean() if nv > 0 else 0.0
        if ((pos_mean != 0.0 and any(pos_contrib == 0.0)) or
                (neg_mean != 0.0 and any(neg_contrib == 0.0))):
            msg = "Cortical mesh is too coarse for requested LocalConnectivity."
            self.log.warning(msg)
            bad_verts = ()
            if pos_mean != 0.0:
                bad_verts = bad_verts + numpy.nonzero(pos_contrib == 0.0)
            if neg_mean != 0.0:
                bad_verts = bad_verts + numpy.nonzero(neg_contrib == 0.0)
            self.log.debug("Problem vertices are: %s" % str(bad_verts))
        pos_hf = numpy.zeros(shape=pos_contrib.shape, dtype=numpy.float64)
        pos_hf[pos_contrib != 0] = pos_mean / pos_contrib[pos_contrib != 0]
        neg_hf = numpy.zeros(shape=neg_contrib.shape, dtype=numpy.float64)
        neg_hf[neg_contrib != 0] = neg_mean / neg_contrib[neg_contrib != 0]
        data[pos_mask] *= pos_hf[indices[pos_mask]]
        data[neg_mask] *= neg_hf[indices[neg_mask]]
        self.matrix_gdist.eliminate_zeros()

        # Then replace unhomogenised result with the spatially homogeneous one...
        if not self.matrix_gdist.has_sorted_indices:
            self.matrix_gdist.sort_indices()

        self.matrix = self.matrix_gdist

    @staticmethod
    def from_file(source_file="local_connectivity_16384.mat"):

        result = LocalConnectivity()

        source_full_path = try_get_absolute_path("tvb_data.local_connectivity", source_file)
        reader = FileReader(source_full_path)
        coo_matrix = reader.read_array(matlab_data_name="LocalCoupling")
        result.matrix = coo_matrix.tocsr()
        return result

    def summary_info(self):
        """
        Gather scientifically interesting summary information from an instance
        of this datatype.
        """
        _, _, v = scipy.sparse.find(self.matrix)
        return narray_summary_info(v, ar_name='matrix-nonzero')

    def compute_sparse_matrix(self):
        """
        NOTE: Before calling this method, the surface field
        should already be set on the local connectivity.

        Computes the sparse matrix for this local connectivity.
        """
        if self.surface is None:
            raise AttributeError('Require surface to compute local connectivity.')

        if surfaces.gdist is getattr(surfaces, "_TVB_GDIST_MODULE", None):
            self.matrix_gdist = surfaces.gdist.surface_local_gdist_matrix(
                self.surface, max_distance=self.cutoff
            )
        else:
            self.matrix_gdist = surfaces.gdist.local_gdist_matrix(
                numpy.ascontiguousarray(self.surface.vertices, dtype=numpy.float64),
                numpy.ascontiguousarray(self.surface.triangles, dtype=numpy.int32),
                max_distance=self.cutoff)

        self.compute()
        # Avoid having a large data-set in memory.
        self.matrix_gdist = None
