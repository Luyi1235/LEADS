"""Convert the current layout's native Mission inputs into the existing GUI forms."""

import RCAIDE

import rcaide_io
from tabs.mission.mission import _rcaide_seg_to_gui
from tabs.mission.widgets.mission_segment_helper import segment_data_fields, segment_rcaide_classes
from .hwb_layout_mission import build_layout_mission


def _round_display_value(value):
    if isinstance(value, list):
        return [_round_display_value(item) for item in value]
    return round(value, 3) if isinstance(value, float) else value


def build_layout_setup(anchors, tracks, fraction, airfoil_directory):
    vehicle, mission, inputs = build_layout_mission(anchors, tracks, fraction, airfoil_directory)
    configuration = RCAIDE.Library.Components.Configs.Config(vehicle)
    configuration.tag = f"layout_{fraction * 100:.1f}_percent"
    configurations = RCAIDE.Library.Components.Configs.Config.Container()
    configurations.append(configuration)

    geometry_data = rcaide_io.vehicle_dict_to_ui_list_structure(
        rcaide_io.make_json_safe(rcaide_io._build_dict_base_with_types(vehicle))
    )
    vehicle_fields = rcaide_io.vehicle_to_ui_format(vehicle)
    vehicle_fields["Center of Gravity"] = [[inputs["takeoff_cg_m"]], 0]
    geometry_data[0] = {label: _round_display_value(value) for label, value in vehicle_fields.items()}

    segment_forms = []
    for segment in mission.segments:
        numerics = segment.state.numerics
        cls = type(segment)
        native_fields = {
            "__type__": f"{cls.__module__}.{cls.__qualname__}",
            "tag": segment.tag,
            "config_tag": configuration.tag,
            "control_points": numerics.number_of_control_points,
            "solver_type": numerics.mission_solver.type,
            "flight_dynamics": rcaide_io.make_json_safe(segment.flight_dynamics),
            "assigned_control_variables": rcaide_io.make_json_safe(segment.assigned_control_variables),
        }
        for choices, fields in zip(segment_rcaide_classes, segment_data_fields, strict=True):
            for name, segment_class in choices.items():
                if segment_class is cls:
                    native_fields.update({key: [getattr(segment, key), 0] for _, _, key in fields[name]})
        segment_forms.append(_rcaide_seg_to_gui(native_fields))

    return {
        "vehicle": vehicle,
        "rcaide_vehicle": geometry_data,
        "rcaide_configs": configurations,
        "propulsor_names": [list(inputs["engines"])],
        "config_data": [],
        "analysis_data": [],
        "rcaide_analyses": {configuration.tag: mission.segments.climb.analyses},
        "mission_data": segment_forms,
        "rcaide_mission": mission,
        "rcaide_results": None,
        "last_performance_result": None,
        "last_performance_label": "",
    }
