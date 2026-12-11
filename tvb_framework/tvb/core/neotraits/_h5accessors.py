# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Framework Package. This package holds all Data Management, and
# Web-UI helpful to run brain-simulations. To use it, you also need to download
# TheVirtualBrain-Scientific Package (for simulators). See content of the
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

import abc
import inspect
import json
import typing
import uuid
import h5py
import numpy
import scipy.sparse

from tvb.basic.neotraits.api import HasTraits, Attr, NArray, Range, TVBEnum
from tvb.datatypes import equations
from tvb.storage.h5.file.exceptions import FileStructureException, MissingDataSetException

_SPARSE_TYPES = tuple(
    cls for cls in (getattr(scipy.sparse, "spmatrix", None), getattr(scipy.sparse, "sparray", None))
    if cls is not None
)


class Accessor(object, metaclass=abc.ABCMeta):
    def __init__(self, trait_attribute, h5file, name=None):
        # type: (Attr, H5File, str) -> None
        """
        :param trait_attribute: A traited attribute
        :param h5file: The parent H5file that contains this Accessor
        :param name: The name of the dataset or attribute in the h5 file.
                     It defaults to the name of the associated traited attribute.
                     If the traited attribute is not a member of a HasTraits then
                     it has no name and you have to provide this parameter
        """
        self.owner = h5file
        self.trait_attribute = trait_attribute

        if name is None:
            name = trait_attribute.field_name

        self.field_name = name

        if self.field_name is None:
            raise ValueError('Independent Accessor {} needs a name'.format(self))

    @abc.abstractmethod
    def load(self):
        pass

    @abc.abstractmethod
    def store(self, val):
        pass

    def __repr__(self):
        cls = type(self)
        return '<{}.{}({}, name="{}")>'.format(
            cls.__module__, cls.__name__, self.trait_attribute, self.field_name
        )


class Scalar(Accessor):
    """
    A scalar in a h5 file that corresponds to a traited attribute.
    Serialized as a global h5 attribute
    """

    def store(self, val):
        # type: (typing.Union[str, int, float]) -> None
        # noinspection PyProtectedMember
        val = self.trait_attribute._validate_set(None, val)
        if val is not None:
            self.owner.storage_manager.set_metadata({self.field_name: val})

    def load(self):
        # type: () -> typing.Union[str, int, float]
        # assuming here that the h5 will return the type we stored.
        # if paranoid do self.trait_attribute.field_type(value)
        if self.owner.metadata_cache is None:
            self.owner.metadata_cache = self.owner.storage_manager.get_metadata()
        if self.field_name in self.owner.metadata_cache:
            return self.owner.metadata_cache[self.field_name]
        else:
            raise MissingDataSetException(self.field_name)


class Uuid(Scalar):
    def store(self, val):
        # type: (uuid.UUID) -> None
        if val is None and not self.trait_attribute.required:
            # this is an optional reference and it is missing
            return
        # noinspection PyProtectedMember
        if not isinstance(val, uuid.UUID):
            raise TypeError("expected uuid.UUID got {}".format(type(val)))
        # urn is a standard encoding, that is obvious an uuid
        # str(gid) is more ambiguous
        self.owner.storage_manager.set_metadata({self.field_name: val.urn})

    def load(self):
        # type: () -> uuid.UUID
        # TODO: handle inexistent field?
        metadata = self.owner.storage_manager.get_metadata()
        if self.field_name in metadata:
            return uuid.UUID(metadata[self.field_name])
        return None


class Enum(Scalar):
    def store(self, val):
        if val is not None:
            self.owner.storage_manager.set_metadata({self.field_name: val.value})

    def load(self):
        metadata = self.owner.storage_manager.get_metadata()
        if self.field_name in metadata:
            return TVBEnum.string_to_enum(list(self.trait_attribute.field_type), str(metadata[self.field_name]))


class DataSetMetaData(object):
    """
    simple container for dataset metadata
    Useful as a cache of global min max values.
    Viewers rely on these for colorbars.
    """

    # noinspection PyShadowingBuiltins
    def __init__(self, min, max, mean, is_finite=True, has_complex=False):
        self.min, self.max, self.mean = min, max, mean
        self.is_finite = is_finite
        self.has_complex = has_complex

    @classmethod
    def from_array(cls, array):
        try:
            return cls(min=array.min(), max=array.max(), mean=array.mean(),
                       is_finite=numpy.isfinite(array).all().item(),
                       has_complex=numpy.iscomplex(array).any().item())
        except (TypeError, ValueError):
            # likely a string array
            return cls(min=None, max=None, mean=None)

    @classmethod
    def from_dict(cls, dikt):
        return cls(min=dikt['Minimum'], max=dikt['Maximum'], mean=dikt['Mean'],
                   is_finite=dikt['IsFinite'], has_complex=dikt["HasComplex"])

    def to_dict(self):
        return {'Minimum': self.min, 'Maximum': self.max, 'Mean': self.mean,
                'IsFinite': self.is_finite, 'HasComplex': self.has_complex}

    def merge(self, other):
        self.min = min(self.min, other.min)
        self.max = max(self.max, other.max)
        self.mean = (self.mean + other.mean) / 2
        self.is_finite = self.is_finite and other.is_finite
        self.has_complex = self.has_complex or other.has_complex


class DataSet(Accessor):
    """
    A dataset in a h5 file that corresponds to a traited NArray.
    """

    def __init__(self, trait_attribute, h5file, name=None, expand_dimension=-1):
        # type: (NArray, H5File, str, int) -> None
        """
        :param trait_attribute: A traited attribute
        :param h5file: The parent H5file that contains this Accessor
        :param name: The name of the dataset in the h5 file.
                     It defaults to the name of the associated traited attribute.
                     If the traited attribute is not a member of a HasTraits then
                     it has no name and you have to provide this parameter
        :param expand_dimension: An int designating a dimension of the array that may grow.
        """
        super(DataSet, self).__init__(trait_attribute, h5file, name)
        self.expand_dimension = expand_dimension
        # Cache metadata for expandable DataSets to avoid multiple reads/writes at append time
        self.meta = None

    def append(self, data, close_file=True, grow_dimension=None):
        # type: (numpy.ndarray, bool, int) -> None
        """
        Method to be called when it is necessary to write slices of data for a large dataset, eg. TimeSeries.
        Metdata for such datasets is written only at file close time, see H5File.close method.
        """
        if not grow_dimension:
            grow_dimension = self.expand_dimension
        self.owner.storage_manager.append_data(
            data,
            self.field_name,
            grow_dimension=grow_dimension,
            close_file=close_file
        )
        # update the cached array min max metadata values
        new_meta = DataSetMetaData.from_array(numpy.array(data))
        if self.meta:
            self.meta.merge(new_meta)
        else:
            # this must be a new file, nothing to merge, set the new meta
            self.meta = new_meta
            self.owner.expandable_datasets.append(self)

    def store(self, data):
        # type: (numpy.ndarray) -> None
        # noinspection PyProtectedMember
        data = self.trait_attribute._validate_set(None, data)
        if data is None:
            return

        store_data = data
        if getattr(data, 'dtype', None) is not None and data.dtype.kind == 'U':
            store_data = numpy.asarray(data, dtype=h5py.string_dtype(encoding='utf-8'))

        self.owner.storage_manager.store_data(store_data, self.field_name)
        # cache some array information
        self.owner.storage_manager.set_metadata(
            DataSetMetaData.from_array(store_data).to_dict(),
            self.field_name
        )

    def _decode_unicode_if_needed(self, data):
        if data is None:
            return None
        attr_dtype = getattr(self.trait_attribute, 'dtype', None)
        if attr_dtype is None:
            return data
        try:
            target_dtype = numpy.dtype(attr_dtype)
        except TypeError:
            return data
        if target_dtype.kind != 'U':
            return data
        if data.dtype.kind in ('O', 'S'):
            decoded = [
                elem.decode('utf-8') if isinstance(elem, (bytes, bytearray)) else str(elem)
                for elem in data.flat
            ]
            out_dtype = str if attr_dtype is str else target_dtype
            return numpy.asarray(decoded, dtype=out_dtype).reshape(data.shape)
        if data.dtype.kind != 'U':
            return data.astype(str if attr_dtype is str else target_dtype)
        return data

    def load(self):
        # type: () -> numpy.ndarray
        if not self.trait_attribute.required:
            data = self.owner.storage_manager.get_data(self.field_name, ignore_errors=True)
        else:
            data = self.owner.storage_manager.get_data(self.field_name)
        return self._decode_unicode_if_needed(data)

    def __getitem__(self, data_slice):
        # type: (typing.Tuple[slice, ...]) -> numpy.ndarray
        return self.owner.storage_manager.get_data(self.field_name, data_slice=data_slice)

    @property
    def shape(self):
        # type: () -> typing.Tuple[int]
        return self.owner.storage_manager.get_data_shape(self.field_name)

    def get_cached_metadata(self):
        """
        Returns cached properties of this dataset, like min max mean etc.
        This cache is useful for large, expanding datasets,
        when we want to avoid loading the whole dataset just to compute a max.
        """
        if self in self.owner.expandable_datasets:
            return self.meta
        meta = self.owner.storage_manager.get_metadata(self.field_name)
        return DataSetMetaData.from_dict(meta)


class EquationScalar(Accessor):
    """
    An attribute in a h5 file that corresponds to a traited Equation.
    """
    KEY_TYPE = 'type'
    KEY_PARAMETERS = 'parameters'

    def __init__(self, trait_attribute, h5file, name=None):
        # type: (Attr, H5File, str) -> None
        """
        :param trait_attribute: A traited Equation attribute
        :param h5file: The parent H5file that contains this Accessor
        :param name: The name of the dataset in the h5 file.
                     It defaults to the name of the associated traited attribute.
                     If the traited attribute is not a member of a HasTraits then
                     it has no name and you have to provide this parameter
        """
        super(EquationScalar, self).__init__(trait_attribute, h5file, name)

    def store(self, data):
        # type: (Equation) -> None
        data = self.trait_attribute._validate_set(None, data)

        eq_meta_dict = {self.KEY_TYPE: str(type(data).__name__),
                        self.KEY_PARAMETERS: data.parameters}

        self.owner.storage_manager.set_metadata({self.field_name: json.dumps(eq_meta_dict)})

    def load(self):
        # type: () -> Equation
        eq_meta_dict = json.loads(self.owner.storage_manager.get_metadata()[self.field_name])

        if eq_meta_dict is None:
            return eq_meta_dict

        eq_type = eq_meta_dict[self.KEY_TYPE]
        eq_class = getattr(equations, eq_type)
        eq_instance = eq_class()
        parameters_dict = eq_meta_dict[self.KEY_PARAMETERS]
        eq_instance.parameters = parameters_dict
        return eq_instance


class Reference(Uuid):
    """
    A reference to another h5 file
    Corresponds to a contained datatype
    """

    def store(self, val):
        # type: (HasTraits) -> None
        """
        The reference is stored as a gid in the metadata.
        :param val: a datatype or a uuid.UUID gid
        """
        if val is None and not self.trait_attribute.required:
            # this is an optional reference and it is missing
            return
        if isinstance(val, HasTraits):
            val = val.gid
        if not isinstance(val, uuid.UUID):
            raise TypeError("expected uuid.UUId or HasTraits, got {}".format(type(val)))
        super(Reference, self).store(val)


class SparseMatrixMetaData(DataSetMetaData):
    """
    Essential metadata for interpreting a sparse matrix stored in h5
    """

    def __init__(self, minimum, maximum, mean, format, dtype, shape):
        super(SparseMatrixMetaData, self).__init__(minimum, maximum, mean)
        self.dtype = dtype
        self.format = format
        self.shape = shape

    @staticmethod
    def parse_shape(shapestr):
        if not shapestr or shapestr[0] != '(' or shapestr[-1] != ')':
            raise ValueError('can not parse shape "{}"'.format(shapestr))
        frags = shapestr[1:-1].split(',')
        return tuple(int(e) for e in frags if e.strip())

    @classmethod
    def from_array(cls, mtx):
        if mtx.data.size == 0:
            minimum, maximum, mean = 0.0, 0.0, 0.0
        else:
            minimum = mtx.data.min()
            maximum = mtx.data.max()
            mean = mtx.data.mean()
        return cls(
            minimum=minimum,
            maximum=maximum,
            mean=mean,
            format=mtx.format,
            dtype=mtx.dtype,
            shape=mtx.shape,
        )

    @classmethod
    def from_dict(cls, dikt):
        return cls(
            minimum=dikt['Minimum'],
            maximum=dikt['Maximum'],
            mean=dikt['Mean'],
            format=dikt['format'],
            dtype=numpy.dtype(dikt['dtype']),
            shape=cls.parse_shape(dikt['Shape']),
        )

    def to_dict(self):
        return {
            'Minimum': self.min,
            'Maximum': self.max,
            'Mean': self.mean,
            'format': self.format,
            'dtype': self.dtype.str,
            'Shape': str(self.shape),
        }


class SparseMatrix(Accessor):
    """
    Stores and loads a scipy.sparse csc or csr matrix/array in h5.
    """
    constructors = {'csr': scipy.sparse.csr_matrix, 'csc': scipy.sparse.csc_matrix}
    array_constructors = (
        {'csr': scipy.sparse.csr_array, 'csc': scipy.sparse.csc_array}
        if getattr(scipy.sparse, 'sparray', None) is not None else {}
    )

    def store(self, mtx):
        # type: (typing.Any) -> None
        # noinspection PyProtectedMember
        mtx = self.trait_attribute._validate_set(None, mtx)
        if mtx is None:
            return
        if not isinstance(mtx, _SPARSE_TYPES):
            raise TypeError("expected scipy.sparse matrix or array, got {}".format(type(mtx)))
        if mtx.format not in self.constructors:
            raise ValueError('sparse format {} not supported'.format(mtx.format))

        if not isinstance(mtx, scipy.sparse.spmatrix) and getattr(mtx, 'ndim', 2) == 2:
            mtx = self.constructors[mtx.format](mtx)

        self.owner.storage_manager.store_data(
            mtx.data,
            'data',
            where=self.field_name
        )
        self.owner.storage_manager.store_data(
            mtx.indptr,
            'indptr',
            where=self.field_name
        )
        self.owner.storage_manager.store_data(
            mtx.indices,
            'indices',
            where=self.field_name
        )
        self.owner.storage_manager.set_metadata(
            SparseMatrixMetaData.from_array(mtx).to_dict(),
            where=self.field_name
        )

    def get_metadata(self):
        meta = self.owner.storage_manager.get_metadata(self.field_name)
        return SparseMatrixMetaData.from_dict(meta)

    def load(self):
        meta = self.get_metadata()
        if meta.format not in self.constructors:
            raise ValueError('sparse format {} not supported'.format(meta.format))
        sparray_cls = getattr(scipy.sparse, 'sparray', None)
        field_type = getattr(self.trait_attribute, 'field_type', None)
        if sparray_cls is not None and inspect.isclass(field_type) and issubclass(field_type, sparray_cls):
            constructor = self.array_constructors[meta.format]
        else:
            constructor = self.constructors[meta.format]
        data = self.owner.storage_manager.get_data(
            'data',
            where=self.field_name,
        )
        indptr = self.owner.storage_manager.get_data(
            'indptr',
            where=self.field_name,
        )
        indices = self.owner.storage_manager.get_data(
            'indices',
            where=self.field_name,
        )
        mtx = constructor((data, indices, indptr), shape=meta.shape, dtype=meta.dtype)
        mtx.sort_indices()
        return mtx


class Json(Scalar):
    """
    A python json like data structure accessor
    This works with simple Attr(list) Attr(dict) List(of=...)
    """

    def __init__(self, trait_attribute, h5file, name=None, json_encoder=None, json_decoder=None):
        super(Json, self).__init__(trait_attribute, h5file, name)
        self.json_encoder = json_encoder
        self.json_decoder = json_decoder

    def store(self, val):
        """
        stores a json in the h5 metadata
        """
        val = json.dumps(val, cls=self.json_encoder)
        self.owner.storage_manager.set_metadata({self.field_name: val})

    def load(self):
        val = self.owner.storage_manager.get_metadata()[self.field_name]
        if self.json_decoder:
            return self.json_decoder().decode(val)
        return json.loads(val)


H5_ATTR_MAX_BYTES = 48000


class JsonSanitizingEncoder(json.JSONEncoder):
    """JSON encoder normalizing NumPy scalars/arrays and UUIDs cleanly."""

    def default(self, obj):
        if isinstance(obj, uuid.UUID):
            return str(obj)
        if isinstance(obj, numpy.bool_):
            return bool(obj)
        if isinstance(obj, numpy.integer):
            return int(obj)
        if isinstance(obj, numpy.floating):
            return float(obj)
        if isinstance(obj, numpy.ndarray):
            return obj.tolist()
        return super().default(obj)


class OverflowSafeJson(Json):
    """
    ``Json`` accessor storing serialized UTF-8 payloads > 48 KB into an
    auxiliary ``_attr_json_<field>`` uint8 dataset instead of exceeding the
    HDF5 64 KB attribute limit, cleanly replacing prior inline or overflow data.
    """

    def __init__(self, trait_attribute, h5file, name=None, json_encoder=None, json_decoder=None):
        super(OverflowSafeJson, self).__init__(
            trait_attribute,
            h5file,
            name=name,
            json_encoder=json_encoder or JsonSanitizingEncoder,
            json_decoder=json_decoder,
        )

    @property
    def _overflow_dataset_name(self):
        return "_attr_json_{}".format(self.field_name)

    def _remove_overflow_dataset(self):
        if (
            self.owner.storage_manager.get_data(
                self._overflow_dataset_name,
                ignore_errors=True,
            )
            is not None
        ):
            self.owner.storage_manager.remove_data(self._overflow_dataset_name)

    def store(self, val):
        if isinstance(val, tuple):
            val = list(val)
        encoded = json.dumps(val, cls=self.json_encoder)
        raw_bytes = encoded.encode("utf-8")
        if len(raw_bytes) <= H5_ATTR_MAX_BYTES:
            self._remove_overflow_dataset()
            self.owner.storage_manager.set_metadata({self.field_name: encoded})
        else:
            self._remove_overflow_dataset()
            self.owner.storage_manager.store_data(
                numpy.frombuffer(raw_bytes, dtype=numpy.uint8),
                self._overflow_dataset_name,
            )
            self.owner.storage_manager.remove_metadata(self.field_name, check_existence=True)
        self.owner.metadata_cache = None

    def load(self):
        raw_arr = self.owner.storage_manager.get_data(
            self._overflow_dataset_name,
            ignore_errors=True,
        )
        if raw_arr is not None:
            decoded = numpy.asarray(raw_arr, dtype=numpy.uint8).tobytes().decode("utf-8")
            if self.json_decoder:
                return self.json_decoder().decode(decoded)
            return json.loads(decoded)

        if self.owner.metadata_cache is None:
            self.owner.metadata_cache = self.owner.storage_manager.get_metadata()
        if self.field_name in self.owner.metadata_cache:
            val = self.owner.metadata_cache[self.field_name]
            if val is None or val == "":
                raise MissingDataSetException(self.field_name)
            if self.json_decoder:
                return self.json_decoder().decode(val)
            return json.loads(val)
        raise MissingDataSetException(self.field_name)


_H5_ATTR_MAX_BYTES = H5_ATTR_MAX_BYTES
_JsonSanitizingEncoder = JsonSanitizingEncoder
_OverflowSafeJson = OverflowSafeJson


class JsonRange(Scalar):
    """
    Stores and loads a Range in the form of a json in h5.
    """

    def store(self, val):
        val = json.dumps(val.__dict__)
        self.owner.storage_manager.set_metadata({self.field_name: val})

    def load(self):
        val = self.owner.storage_manager.get_metadata()[self.field_name]
        loaded_val = json.loads(val)
        range_items = list(loaded_val.values())
        return Range(range_items[0], range_items[1], range_items[2])


class ReferenceList(Json):

    def store(self, val):
        gids = [dt.gid.hex for dt in val]
        super(ReferenceList, self).store(gids)


class JsonFinal(Json):
    """
    A python json like data structure accessor meant to be used with Final(dict)
    """

    class StateVariablesEncoder(JsonSanitizingEncoder):
        def default(self, o):
            if isinstance(o, numpy.ndarray):
                return o.tolist()
            return super(JsonFinal.StateVariablesEncoder, self).default(o)

    class StateVariablesDecoder(json.JSONDecoder):
        def __init__(self):
            json.JSONDecoder.__init__(self, object_hook=self.dict_array)

        def dict_array(self, dictionary):
            dict_array = {}
            for k, v in dictionary.items():
                dict_array.update({k: numpy.array(v)})
            return dict_array

    def __init__(self, trait_attribute, h5file, name=None):
        super(JsonFinal, self).__init__(trait_attribute, h5file, name, self.StateVariablesEncoder,
                                        self.StateVariablesDecoder)
