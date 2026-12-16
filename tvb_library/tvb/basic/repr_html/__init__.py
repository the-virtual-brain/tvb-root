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

"""Rich HTML Jupyter representation primitives for TVB objects."""

from .plots import (
    HtmlSnippet,
    PlotGallery,
    matrix_heatmap_html,
    network_sparsity_spy_html,
    prior_svg_thumbnail,
    svg_distribution_pdf,
    svg_loss_curve,
    svg_sample_histogram,
)
from .renderer import DetailTable, ReprHTMLMixin, VisualBlock, format_value, html_repr, peek_trait

__all__ = [
    "DetailTable",
    "HtmlSnippet",
    "PlotGallery",
    "ReprHTMLMixin",
    "VisualBlock",
    "format_value",
    "html_repr",
    "matrix_heatmap_html",
    "network_sparsity_spy_html",
    "peek_trait",
    "prior_svg_thumbnail",
    "svg_distribution_pdf",
    "svg_loss_curve",
    "svg_sample_histogram",
]
