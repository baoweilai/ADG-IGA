"""Import the shared single-atom IGA implementation."""

from iga_common.atom.adaptivity.refinement import (
    RefinementInfo,
    replace,
    Patch,
    SupportIndicator,
    SupportEstimate,
    DorflerMarking,
    make_support_indicator,
    mark_support_indicator_dorfler,
    replace_marked_support_regions,
)
