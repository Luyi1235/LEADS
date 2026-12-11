# RCAIDE_GUI/tabs/visualize_geometry/core_3d_viewer.py

# RCAIDE Imports
import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Components.Airfoils import Airfoil
from RCAIDE.Library.Plots.Geometry.generate_3d_wing_points      import *
from RCAIDE.Library.Plots.Geometry.generate_3d_fuselage_points  import *
from RCAIDE.Library.Plots.Geometry.generate_3d_fuel_tank_points import *
from RCAIDE.Library.Plots.Geometry.generate_3d_nacelle_points   import *
from RCAIDE.Library.Components                                   import Component
from RCAIDE.Library.Plots.Geometry.generate_3d_cargo_bay_points import generate_3d_cargo_bay_points
from RCAIDE.Library.Plots.Geometry.generate_3d_lopa_points      import generate_3d_lopa_points
from RCAIDE.Library.Plots.Geometry.generate_3d_torus_points     import generate_3d_torus_points
from RCAIDE.Library.Plots.Geometry.generate_3d_cabin_points     import generate_3d_cabin_points
from RCAIDE.Library.Plots.Geometry.generate_3d_cuboid_points    import generate_3d_cuboid_points
from RCAIDE.Library.Plots.Geometry.generate_3d_propulsor_points import generate_3d_propulsor_points
from RCAIDE.Library.Plots.Geometry.plot_3d_rotor                import generate_3d_blade_points, generate_vtk_object
from RCAIDE.Library.Plots.Geometry.plot_3d_vehicle              import add_lopa_seats
from RCAIDE.Library.Methods.Geometry.Planform                   import fuselage_planform, wing_planform, compute_fuel_volume
from RCAIDE.Library.Methods.Geometry.LOPA                       import compute_layout_of_passenger_accommodations

# PyQt imports
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QTreeWidget, QPushButton, QTreeWidgetItem, QHeaderView, QLabel, QToolBar, QColorDialog, QSpacerItem, QSizePolicy, QFrame, QLineEdit, QScrollArea
from PyQt6.QtWidgets import QAbstractSpinBox, QDoubleSpinBox, QMessageBox, QSlider
from PyQt6.QtCore import QSignalBlocker, Qt, QTimer, pyqtSignal
from tabs import TabWidget
from pyvistaqt import QtInteractor
from PyQt6.QtGui import QIcon

# Python imports
import matplotlib.colors as mcolors
import pyvista as pv
import numpy as np
import rcaide_io
import os
from copy import deepcopy
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals

# ------------------------------------------------------------------------------
# make_object
# ------------------------------------------------------------------------------
class CustomInteractorStyle(vtkInteractorStyleTrackballCamera):
    def __init__(self, parent=None):
        super().__init__()
        self.AddObserver("KeyPressEvent", self.on_key_press)  # type: ignore

    def on_key_press(self, obj, event):
        key = self.GetInteractor().GetKeySym()
        camera = self.GetInteractor().GetRenderWindow(
        ).GetRenderers().GetFirstRenderer().GetActiveCamera()

        # Example custom camera controls
        if key == "Down":
            camera.Pitch(10)  # Pitch up by 10 degrees
        elif key == "Up":
            camera.Pitch(-10)  # Pitch down by 10 degrees
        elif key == "Left":
            camera.Yaw(-10)  # Yaw left by 10 degrees
        elif key == "Right":
            camera.Yaw(10)  # Yaw right by 10 degrees

        self.GetInteractor().GetRenderWindow().Render()  # Render the changes

_DEFAULT_OPACITY = {
    "Fuselages":    0.5,
    "Wings":        0.5,
    "Nacelles":     1.0,
    "Propulsors":   0.5,
    "Booms":        1.0,
    "Fuel Tanks":   0.5,
    "Cargo Bays":   0.6,
    "Landing Gear": 1.0,
    "Cabins":       0.75,
    "Systems":      0.8,
}

class ColorBar(QWidget):
    def __init__(self, parts_dict, color_changed):
        super().__init__()
        self.setFixedWidth(180)

        self.layout = QVBoxLayout()
        self.layout.setContentsMargins(0, 5, 5, 0)
        self.layout.setSpacing(10)
        self.setLayout(self.layout)

        self.part_controls = {}
        self.color_changed = color_changed

        for index, part_name in enumerate(parts_dict):
            # Set colorbar label
            title = QLabel(part_name)
            self.layout.addWidget(title)

            # Set Transparency
            opacity_row = QHBoxLayout()
            opacity_label = QLabel("Transparency:")
            default_opacity = _DEFAULT_OPACITY.get(part_name, 1.0)
            opacity_input = QLineEdit(f"{default_opacity:.2f}")
            opacity_input.setFixedWidth(50)
            opacity_input.setStyleSheet("background-color: white; color: black;")
            opacity_input.editingFinished.connect(
                lambda name=part_name, box=opacity_input: self.opacity_changed(name, box)
            )
            opacity_row.addWidget(opacity_label)
            opacity_row.addWidget(opacity_input)
            self.layout.addLayout(opacity_row)

            # Set color
            color_row = QHBoxLayout()
            color_label = QLabel("Color:")
            color_label.setStyleSheet("color: white;")
            color_buttom = QPushButton()
            color_buttom.setFixedSize(30, 20)
            color_buttom.setStyleSheet("background-color: #d3d3d3; border: 1px solid #888;")
            color_buttom.clicked.connect(lambda _, name=part_name: self.pick_color(name))
            color_row.addWidget(color_label)
            color_row.addWidget(color_buttom)
            self.layout.addLayout(color_row)

            #Put all buttom and opacity variable in part_controls make it easy to find
            self.part_controls[part_name] = {
                "opacity_input": opacity_input,
                "color_buttom": color_buttom
            }

            #add separate line
            if index < len(parts_dict)-1:
                line = QFrame()
                line.setFrameShape(QFrame.Shape.HLine)
                line.setFrameShadow(QFrame.Shadow.Sunken)
                self.layout.addWidget(line)

        # Spacer to push everything up
        self.layout.addSpacerItem(QSpacerItem(10, 10, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding))

    def pick_color(self, part_name):
        color = QColorDialog.getColor(options=QColorDialog.ColorDialogOption.ShowAlphaChannel)
        buttom = self.part_controls[part_name]["color_buttom"]
        buttom.setStyleSheet(f"background-color: {color.name()}; border: 1px solid #888;")
        self.color_changed(part_name, color=color)

    def opacity_changed(self, part_name, edit_val):
        if edit_val:
            val = float(edit_val.text())
            val = max(0.0, min(1.0, val))
        else:
            val = 1.0
        edit_val.setText(f"{val:.2f}")
        self.color_changed(part_name, opacity=val)

    def update_parts(self, new_parts_dict, opacity_defaults=None):
        # After load the geometry, upload the color buttom and opacity value
        for part_name, actors in new_parts_dict.items():
            enabled = bool(actors)
            controls = self.part_controls.get(part_name, {})
            if controls:
                # Make the function work
                controls["opacity_input"].setEnabled(enabled)
                controls["color_buttom"].setEnabled(enabled)
                # Reset to per-component default
                opacity = (opacity_defaults or _DEFAULT_OPACITY).get(part_name, 1.0)
                controls["opacity_input"].setText(f"{opacity:.2f}")
                if part_name == "Fuselage":
                    controls["color_buttom"].setStyleSheet("background-color: #648eee; border: 1px solid #888;")
                else:
                    controls["color_buttom"].setStyleSheet("background-color: #d3d3d3; border: 1px solid #888;")

class CustomPanInteractorStyle(vtkInteractorStyleTrackballCamera):
    def __init__(self, parent=None):
        super().__init__()
        self.AddObserver("MouseMoveEvent", self.on_mouse_move)  # moniter the mouse move
        self.AddObserver("LeftButtonPressEvent", self.on_left_button_down)
        self.AddObserver("LeftButtonReleaseEvent", self.on_left_button_up)
        self.is_panning = False
        self.last_x = None
        self.last_y = None

    def on_left_button_down(self, obj, event):
        interactor = self.GetInteractor()
        self.last_x, self.last_y = interactor.GetEventPosition()
        self.is_panning = True
        self.OnLeftButtonDown()

    def on_left_button_up(self, obj, event):
        self.is_panning = False
        self.OnLeftButtonUp()

    def on_mouse_move(self, obj, event):
        if not self.is_panning:
            return

        interactor = self.GetInteractor()
        current_x, current_y = interactor.GetEventPosition()

        dx = current_x - self.last_x
        dy = current_y - self.last_y

        renderer = self.GetDefaultRenderer()
        camera = renderer.GetActiveCamera()

        step_size = 0.02  
        focal_point = list(camera.GetFocalPoint())

        focal_point[0] -= dx * step_size  
        focal_point[1] += dy * step_size  

        camera.SetFocalPoint(focal_point)

        self.last_x = current_x
        self.last_y = current_y

        interactor.GetRenderWindow().Render()  

class VisualizeGeometryWidget(TabWidget):
    layout_path_changed = pyqtSignal()
    layout_mission_requested = pyqtSignal()
    def __init__(self, show_lopa=True, show_fuel_tanks=True, show_cargo_bays=True, start_interactor=True):
        super(VisualizeGeometryWidget, self).__init__()
        self._show_lopa        = show_lopa
        self._show_fuel_tanks  = show_fuel_tanks
        self._show_cargo_bays  = show_cargo_bays
        # Embedded previews should not start their own VTK event loop.
        self._start_interactor = start_interactor

        base_layout = QHBoxLayout()
        tree_layout = QVBoxLayout()
        main_layout = QVBoxLayout()
        graph_layout = QHBoxLayout()

        # self.label = QLabel("Click Display Button to View VTK")
        # main_layout.addWidget(self.label)

        self.render_window_interactor = None
        self.renderer = None
        self.get_camera = None
        self.pen_style = False

        self.wing_actors         = []
        self.fuselage_actors     = []
        self.nacelle_actors      = []
        self.propulsor_actors    = []
        self.boom_actors         = []
        self.fuel_tank_actors    = []
        self.cargo_bay_actors    = []
        self.landing_gear_actors = []
        self.cabin_actors        = []
        self.system_actors       = []

        solve_button = QPushButton("Display")
        solve_button.clicked.connect(self.run_solve)

        self.tree = QTreeWidget()
        self.init_tree()
        tree_layout.addWidget(solve_button)
        tree_layout.addWidget(self.tree)

        # base_layout.addLayout(tree_layout, 3)
        base_layout.addLayout(main_layout)

        # add toolbar 
        main_layout.addWidget(self.add_toolbar())

        # Creating PyVista Qt widget
        self.plotter = QtInteractor(self)
        self.vtkWidget = self.plotter  # alias so feature files keep working
        self.update_toolbar()

        self.colorbar_widget = None
        graph_layout.addWidget(self.colorbar())
        if start_interactor:
            self._add_morph_controls(main_layout, graph_layout)
        graph_layout.addWidget(self.plotter)

        graph_widget = QWidget()
        graph_widget.setLayout(graph_layout)
        main_layout.addWidget(graph_widget)

        base_widget = QWidget()
        base_widget.setLayout(base_layout)

        self.setLayout(base_layout)

        # Store selected option
        self.selected_option = None

    def _add_morph_controls(self, main_layout, graph_layout):
        self._transition = None
        self._morph_actors = {}
        self._aircraft_parts = None
        self._aircraft_actors = []
        self._legacy_fade = False
        self._legacy_opacity_overrides = {}
        self._hwb_layout = False
        self._hwb_anchors = None
        self.morph_button = QPushButton("VLM Patches")
        self.morph_button.setCheckable(True)
        self.morph_button.setToolTip("Show the continuous 737-to-BWB VLM camber surfaces and patch weights")
        self.morph_button.clicked.connect(self.set_morph_preview)
        self.toolbar.addSeparator()
        self._morph_action = self.toolbar.addWidget(self.morph_button)

        self._morph_controls = QWidget()
        controls = QHBoxLayout(self._morph_controls)
        self._morph_start = QPushButton("737")
        self._morph_start.clicked.connect(lambda: self.morph_slider.setValue(0))
        controls.addWidget(self._morph_start)
        self.morph_slider = QSlider(Qt.Orientation.Horizontal)
        self.morph_slider.setRange(0, 1000)
        self.morph_slider.setSingleStep(1)
        self.morph_slider.setAccessibleName("Transition percentage from 737 to BWB")
        self.morph_slider.valueChanged.connect(self._transition_value_changed)
        self.morph_slider.sliderReleased.connect(self._finish_transition_drag)
        self._transition_drag_timer = QTimer(self)
        self._transition_drag_timer.setSingleShot(True)
        self._transition_drag_timer.timeout.connect(self._render_transition_drag)
        controls.addWidget(self.morph_slider, 1)
        self._morph_mid = QPushButton("50% HWB")
        self._morph_mid.clicked.connect(lambda: self.morph_slider.setValue(500))
        self._morph_mid.hide()
        controls.addWidget(self._morph_mid)
        self._morph_end = QPushButton("BWB")
        self._morph_end.clicked.connect(lambda: self.morph_slider.setValue(1000))
        controls.addWidget(self._morph_end)
        self._morph_percent = QDoubleSpinBox()
        self._morph_percent.setRange(0, 100)
        self._morph_percent.setDecimals(1)
        self._morph_percent.setSingleStep(0.1)
        self._morph_percent.setSuffix("%")
        self._morph_percent.setKeyboardTracking(False)
        self._morph_percent.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self._morph_percent.setMinimumWidth(75)
        self._morph_percent.setAccessibleName("Layout percentage")
        self._morph_percent.setToolTip("Type a layout percentage and press Enter")
        self._morph_percent.valueChanged.connect(lambda percent: self.morph_slider.setValue(round(percent * 10)))
        controls.addWidget(self._morph_percent)
        self.layout_mission_button = QPushButton("Run Mission")
        self.layout_mission_button.clicked.connect(self.layout_mission_requested)
        self.layout_mission_button.hide()
        controls.addWidget(self.layout_mission_button)
        self._close_layout = QPushButton("Close path")
        self._close_layout.clicked.connect(self.close_hwb_layout)
        self._close_layout.hide()
        controls.addWidget(self._close_layout)
        self._morph_controls.hide()
        main_layout.addWidget(self._morph_controls)

        self._morph_sidebar = QWidget()
        self._morph_sidebar.setFixedWidth(250)
        sidebar = QVBoxLayout(self._morph_sidebar)
        title = QLabel("VLM camber surfaces")
        sidebar.addWidget(title)
        self._morph_weights = QTreeWidget()
        self._morph_weights.setHeaderLabels(["Patch", "Weight"])
        self._morph_weights.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._morph_weights.setColumnWidth(1, 62)
        self._morph_weights.setRootIsDecorated(False)
        sidebar.addWidget(self._morph_weights)
        self._morph_sidebar.hide()
        graph_layout.addWidget(self._morph_sidebar)

    def set_morph_preview(self, enabled, *, redraw=True):
        if enabled and not self._morph_actors:
            try:
                if self._transition is None:
                    from VnV.Vehicles import Boeing_737, BWB
                    from cross_layout_morphing.reference_cases.whole_vehicle_transition import (
                        build_737_bwb_whole_vehicle_transition,
                    )

                    source = Boeing_737.vehicle_setup()
                    target = BWB.vehicle_setup()
                    for vehicle in (source, target):
                        for wing in vehicle.wings:
                            wing_planform(wing)
                    self._transition = build_737_bwb_whole_vehicle_transition(
                        source, target, n_spanwise_panels=24, n_chordwise_panels=8,
                    )
                self._build_morph_scene()
            except Exception as error:
                self.set_morph_preview(False, redraw=False)
                if self.isVisible():
                    self.run_solve()
                QMessageBox.warning(self, "737 to BWB", str(error))
                return
        if not enabled and self._morph_actors:
            self._clear_transition_scene()
            self._morph_actors.clear()
            self._morph_weights.clear()

        self.morph_button.setChecked(enabled)
        self.morph_button.setText("Aircraft View" if enabled else "VLM Patches")
        self._morph_controls.setVisible(enabled or self._aircraft_parts is not None)
        self._morph_sidebar.setVisible(enabled)
        self.colorbar_scroll.setVisible(not enabled)
        if not enabled and redraw:
            if self._aircraft_parts is None:
                self.run_solve()
            else:
                self._show_aircraft_morph()

    def enable_aircraft_morph(self, *, legacy_fade=False):
        from VnV.Vehicles import Boeing_737, BWB
        from .aircraft_morph import build_aircraft_morph

        parts = build_aircraft_morph(
            VisualizeGeometryWidget._draw_vehicle, Boeing_737.vehicle_setup(), BWB.vehicle_setup(),
            legacy_fade=legacy_fade,
        )
        self._aircraft_parts = parts
        self._set_hwb_layout_controls(False)
        self._legacy_fade = legacy_fade
        self._legacy_opacity_overrides.clear()
        self.morph_slider.setToolTip("Legacy fade preview" if legacy_fade else "Aircraft layout")
        self.set_morph_preview(False, redraw=False)
        self._show_aircraft_morph()

    def enable_hwb_layout(self, fraction=0.5, *, three_engine_bwb=False):
        from .hwb_layout_path import build_hwb_layout_path, build_hwb_layout_vehicles

        vehicles = build_hwb_layout_vehicles(three_engine_bwb=three_engine_bwb)
        parts = build_hwb_layout_path(VisualizeGeometryWidget._draw_vehicle, vehicles)
        self.set_morph_preview(False, redraw=False)
        self._aircraft_parts = parts
        self._legacy_fade = False
        self._legacy_opacity_overrides.clear()
        self._set_hwb_layout_controls(True)
        self._hwb_anchors = vehicles
        self._morph_end.setText("BWB (3 engines)" if three_engine_bwb else "BWB (2 engines)")
        self._morph_controls.show()
        self._aircraft_actors.clear()
        self.morph_slider.setValue(round(fraction * 1000))
        self._show_aircraft_morph()
        self.layout_mission_button.setVisible(not three_engine_bwb)
        self.layout_path_changed.emit()

    def _set_hwb_layout_controls(self, enabled):
        self._transition_drag_timer.stop()
        was_enabled = self._hwb_layout
        self._hwb_layout = enabled
        self._morph_mid.setVisible(enabled)
        self._close_layout.setVisible(enabled)
        self._morph_action.setVisible(not enabled)
        if not enabled:
            self._hwb_anchors = None
            self._morph_end.setText("BWB")
            self.layout_mission_button.hide()
            if was_enabled:
                self.layout_path_changed.emit()
        if enabled:
            self.morph_slider.setToolTip("Exterior geometry through the 737, HWB and BWB anchors")

    def close_hwb_layout(self):
        self.clear_aircraft_morph()
        self.set_morph_preview(False)

    def evaluate_hwb_layout(self, airfoil_directory, *, spanwise=24, chordwise=12):
        from .hwb_layout_analysis import build_screening_vehicle, evaluate_fixed_condition

        if self._hwb_anchors is None:
            raise ValueError("Open a continuous layout and select a slider position first.")
        fraction = self.morph_slider.value() / 1000
        vehicle = build_screening_vehicle(self._hwb_anchors, self._aircraft_parts, fraction, airfoil_directory)
        return fraction, evaluate_fixed_condition(vehicle, spanwise=spanwise, chordwise=chordwise, trim=True)

    def clear_aircraft_morph(self):
        self._aircraft_parts = None
        self._aircraft_actors.clear()
        self._legacy_fade = False
        self._legacy_opacity_overrides.clear()
        self._set_hwb_layout_controls(False)

    def _clear_transition_scene(self):
        renderer = self.plotter.renderer
        lights = list(renderer.GetLights())
        self.plotter.clear()
        for light in lights:
            renderer.AddLight(light)

    def _show_aircraft_morph(self):
        self._aircraft_actors.clear()
        self._clear_transition_scene()
        for group in self.part_actors.values():
            group.clear()
        self.renderer = self.plotter.renderer
        opacity_defaults = {
            name: 0.0 for name in ("Cabins", "Cargo Bays", "Fuel Tanks", "Systems", "Landing Gear")
        }
        for part in self._aircraft_parts:
            mesh = part.mesh.copy()
            actor = self.plotter.add_mesh(
                mesh, copy_mesh=False, render=False, reset_camera=False,
                show_scalar_bar=False,
            )
            actor.GetProperty().DeepCopy(part.style.GetProperty())
            if part.group in {"Wings", "Fuselages", "Nacelles", "Propulsors", "Booms"}:
                normals = vtkPolyDataNormals()
                normals.SetInputData(mesh)
                normals.SplittingOff()
                actor.GetMapper().SetInputConnection(normals.GetOutputPort())
                actor.GetProperty().SetInterpolationToPhong()
            if not self._legacy_fade:
                actor.GetProperty().SetOpacity(opacity_defaults.get(part.group, 1.0))
            self.part_actors[part.group].append(actor)
            self._aircraft_actors.append((part, mesh, actor))
        self._update_transition_view(self.morph_slider.value())
        self.colorbar_widget.update_parts(self.part_actors, None if self._legacy_fade else opacity_defaults)
        self.isometric_function()

    def _transition_value_changed(self, value):
        if self._hwb_layout and self.morph_slider.isSliderDown() and 0 < value < 500:
            self._set_transition_percentage(value)
            if not self._transition_drag_timer.isActive():
                self._transition_drag_timer.start(0)
        else:
            self._transition_drag_timer.stop()
            self._update_transition_view(value)

    def _render_transition_drag(self):
        self._update_transition_view(self.morph_slider.value(), interactive=True)

    def _finish_transition_drag(self):
        self._transition_drag_timer.stop()
        value = self.morph_slider.value()
        if self._hwb_layout and 0 < value < 500:
            self._update_transition_view(value)

    def _set_transition_percentage(self, value):
        with QSignalBlocker(self._morph_percent):
            self._morph_percent.setValue(value / 10)

    def _update_transition_view(self, value, *, interactive=False):
        self._set_transition_percentage(value)
        if self._morph_actors:
            self._update_morph_scene(value)
        elif self._aircraft_actors:
            alpha = value / 1000
            for part, mesh, actor in self._aircraft_actors:
                scale = part.scale_at(alpha)
                active = scale > 0
                actor.SetVisibility(active)
                if active:
                    if getattr(part, "surface", None) is not None:
                        mesh.copy_from(part.mesh_at(alpha, interactive=interactive), deep=False)
                    else:
                        mesh.points = (part.points_at(alpha, interactive=True) if interactive
                                       else part.points_at(alpha))
                    if self._legacy_fade:
                        base = self._legacy_opacity_overrides.get(
                            part.group, part.style.GetProperty().GetOpacity()
                        )
                        actor.GetProperty().SetOpacity(base * scale)
            self.renderer.ResetCameraClippingRange()
            self.plotter.render()

    def _build_morph_scene(self):
        colors = {
            "wing": "#417fc5",
            "blended_wing_body": "#417fc5",
            "horizontal_tail": "#d98b32",
            "vertical_tail": "#258c69",
            "fuselage_vlm_surface": "#8190a4",
        }
        self._aircraft_actors.clear()
        self._clear_transition_scene()
        self.renderer = self.plotter.renderer
        self.render_window_interactor = self.vtkWidget.GetRenderWindow().GetInteractor()
        self.render_window_interactor.SetInteractorStyle(CustomInteractorStyle())
        self.render_window_interactor.Initialize()
        self.pen_style = False
        self.get_camera = self.renderer.GetActiveCamera()
        self.renderer.SetBackground(1, 1, 1)
        state = self._transition.evaluate(self.morph_slider.value() / 1000)
        for patch_id, points in state.points.items():
            index = np.arange(points.shape[0] * points.shape[1]).reshape(points.shape[:2])
            corners = np.column_stack([
                side.ravel() for side in
                (index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:])
            ])
            faces = np.column_stack([np.full(len(corners), 4), corners])
            mesh = pv.PolyData(points.reshape(-1, 3).copy(), faces.ravel())
            patch = self._transition.source.patches[patch_id]
            actor = self.plotter.add_mesh(
                mesh, color=colors.get(patch.role, "#8190a4"), name=patch_id,
                copy_mesh=False, render=False, reset_camera=False,
            )
            row = QTreeWidgetItem([f"{patch.role.replace('_', ' ')} · {patch.side}", ""])
            row.setToolTip(0, f"{row.text(0)}\n{patch_id}")
            self._morph_weights.addTopLevelItem(row)
            self._morph_actors[patch_id] = (mesh, actor, row)
        self._update_morph_scene(self.morph_slider.value())
        self.isometric_function()

    def _update_morph_scene(self, value):
        if not self._morph_actors:
            return
        state = self._transition.evaluate(value / 1000)
        for patch_id, (mesh, actor, row) in self._morph_actors.items():
            mesh.points = state.points[patch_id].reshape(-1, 3).copy()
            weight = float(state.activation_weights[patch_id])
            actor.SetVisibility(weight > 1e-8)
            actor.GetProperty().SetOpacity(weight)
            row.setText(1, f"{weight:.1%}")
        self.renderer.ResetCameraClippingRange()
        self.plotter.render()
        
    def colorbar(self):
        self.part_actors = {
            "Fuselages":    self.fuselage_actors,
            "Wings":        self.wing_actors,
            "Nacelles":     self.nacelle_actors,
            "Propulsors":   self.propulsor_actors,
            "Booms":        self.boom_actors,
            "Fuel Tanks":   self.fuel_tank_actors,
            "Cargo Bays":   self.cargo_bay_actors,
            "Landing Gear": self.landing_gear_actors,
            "Cabins":       self.cabin_actors,
            "Systems":      self.system_actors,
        }

        def color_changed(part_name, color=None, opacity=None):
            for actor in self.part_actors.get(part_name, []):
                temp = actor.GetProperty()
                if color:
                    temp.SetColor(color.redF(), color.greenF(), color.blueF())
                    temp.SetOpacity(color.alphaF())
                if opacity is not None:
                    temp.SetOpacity(opacity)
            if getattr(self, "_legacy_fade", False) and self._aircraft_actors:
                if opacity is not None:
                    self._legacy_opacity_overrides[part_name] = opacity
                elif color:
                    self._legacy_opacity_overrides[part_name] = color.alphaF()
                self._update_transition_view(self.morph_slider.value())
            self.vtkWidget.GetRenderWindow().Render()

        self.colorbar_widget = ColorBar(self.part_actors, color_changed)
        self.colorbar_widget.setFixedWidth(180)

        scroll = QScrollArea()
        scroll.setWidget(self.colorbar_widget)
        scroll.setWidgetResizable(False)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFixedWidth(200)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.colorbar_scroll = scroll
        return scroll

    def add_toolbar(self):
        self.toolbar = QToolBar("Tools")

        current_dir = os.path.dirname(os.path.abspath(__file__))

        self.pan_button = QPushButton("Pan")
        self.pan_button.setToolTip("Pan Mode")

        self.zoom_in_button = QPushButton("Zoom In")
        self.zoom_in_button.setToolTip("Zoom In")

        self.zoom_out_button = QPushButton("Zoom Out")
        self.zoom_out_button.setToolTip("Zoom Out")

        self.front_button = QPushButton("Front")
        self.front_button.setToolTip("Front")

        self.side_button = QPushButton("Side")
        self.side_button.setToolTip("Side")

        self.top_button = QPushButton("Top")
        self.top_button.setToolTip("Top")

        self.isometric_button = QPushButton("Isometric")
        self.isometric_button.setToolTip("Isometric")

        # Add buttons to toolbar
        self.toolbar.addWidget(self.pan_button)
        self.toolbar.addWidget(self.zoom_in_button)
        self.toolbar.addWidget(self.zoom_out_button)
        self.toolbar.addWidget(self.front_button)
        self.toolbar.addWidget(self.side_button)
        self.toolbar.addWidget(self.top_button)
        self.toolbar.addWidget(self.isometric_button)

        return self.toolbar
    
    def enable_pan_mode(self):
        if self.pen_style:
            custom_style = CustomInteractorStyle()
            self.render_window_interactor.SetInteractorStyle(custom_style)
            self.reset_camera_focus_to_center()
            self.pen_style = False
        else:
            pan_style = CustomPanInteractorStyle()
            pan_style.SetDefaultRenderer(self.renderer)
            self.render_window_interactor.SetInteractorStyle(pan_style)
            self.pen_style = True
        self.render_window_interactor.Initialize()
        self.render_window_interactor.Render()
    
    def reset_camera_focus_to_center(self):
        # Gets the boundaries of all objects in the scene
        bounds = self.renderer.ComputeVisiblePropBounds() 

        center_x = (bounds[0] + bounds[1]) / 2
        center_y = (bounds[2] + bounds[3]) / 2
        center_z = (bounds[4] + bounds[5]) / 2

        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(center_x, center_y, center_z) 

    def zoom_in(self):
        self.get_camera.Zoom(1.2) 
        self.vtkWidget.GetRenderWindow().Render()

    def zoom_out(self):
        self.get_camera.Zoom(0.8)  
        self.vtkWidget.GetRenderWindow().Render()

    def set_view_function(self, Postion, Videup): 
        self.get_camera.SetFocalPoint(0, 0, 0)
        self.get_camera.SetPosition(*Postion) 
        self.get_camera.SetViewUp(*Videup)
        self.renderer.ResetCamera() 
        self.get_camera.Zoom(1.5)  
        self.reset_camera_focus_to_center()
        self.vtkWidget.GetRenderWindow().Render()

    def front_function(self):
        bounds = self.renderer.ComputeVisiblePropBounds()
        self.set_view_function((-(bounds[1]-bounds[0])/2, 0, 0),(0, 0, 1))

    def side_function(self):
        bounds = self.renderer.ComputeVisiblePropBounds()
        self.set_view_function((0, -(bounds[3]-bounds[2]), 0),(0, 0, 1))

    def top_function(self):
        bounds = self.renderer.ComputeVisiblePropBounds()
        self.set_view_function((0, 0, (bounds[3]-bounds[2])),(0, 1, 0))
    
    def isometric_function(self):
        bounds = self.renderer.ComputeVisiblePropBounds()
        self.set_view_function((-bounds[5], -bounds[5], bounds[5]),(0, 0, 1))

    def init_tree(self):
        self.tree.setColumnCount(1)
        self.tree.setHeaderLabels(["Plot Options"])

        header = self.tree.header()
        assert header is not None
        header.setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents)

        for category, options in self.plot_options.items():
            category_item = QTreeWidgetItem([category])
            self.tree.addTopLevelItem(category_item)
            for option in options:
                option_item = QTreeWidgetItem([option])
                category_item.addChild(option_item)

        # Connect signal for item selection
        self.tree.itemClicked.connect(self.on_item_clicked)

    def on_item_clicked(self, item, column):
        # Ensure only one selection at a time
        parent = item.parent()
        if parent:
            for i in range(parent.childCount()):
                parent.child(i).setSelected(False)
        item.setSelected(True)
        self.selected_option = item.text(0)       
     
    def run_solve(self):
        # Clear previous scene and actor lists
        if self.renderer is not None:
            self.renderer.RemoveAllViewProps()
        self.wing_actors.clear()
        self.fuselage_actors.clear()
        self.nacelle_actors.clear()
        self.propulsor_actors.clear()
        self.propulsor_actors.clear()
        self.boom_actors.clear()
        self.fuel_tank_actors.clear()
        self.cargo_bay_actors.clear()
        self.landing_gear_actors.clear()
        self.cabin_actors.clear()
        self.system_actors.clear()

        self.renderer = self.plotter.renderer
        self.render_window_interactor = self.vtkWidget.GetRenderWindow().GetInteractor()

        self._draw_vehicle(deepcopy(rcaide_io.vehicle))

        # Set camera and background
        cam = self.renderer.GetActiveCamera()
        cam.SetPosition(-1, -1, 0.35)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetViewUp(0, 0, 1)
        self.renderer.ResetCamera()
        self.renderer.SetBackground(1.0, 1.0, 1.0)

        # Use the custom interactor style
        custom_style = CustomInteractorStyle()
        self.render_window_interactor.SetInteractorStyle(custom_style)

        # self.vtkWidget.show()
        # Start the VTK interactor
        self.render_window_interactor.Initialize()
        # Skip Start() for embedded previews.
        # Full visualization starts VTK; embedded previews only render.
        if self._start_interactor:
            self.render_window_interactor.Start()
        self.get_camera=self.renderer.GetActiveCamera()
        if rcaide_io.vehicle.wings:
            self.colorbar_widget.update_parts(self.part_actors)
        self.isometric_function()

    def _draw_vehicle(self, geometry, *, main_wing_actors=None):
        wing_color           = 'grey'
        fuselage_color       = 'grey'
        nacelle_color        = 'grey'
        propulsor_color      = 'grey'
        boom_color           = 'grey'
        fuel_tank_color      = 'orange'
        rotor_color          = 'black'
        cargo_bay_color      = 'blue'
        battery_color        = 'green'
        landing_gear_color   = 'grey'
        cabin_color          = 'grey'
        systems_color        = 'black'
        wing_opacity         = 0.5
        fuselage_opacity     = 0.5
        nacelle_opacity      = 0.5
        propulsor_opacity    = 0.5
        fuel_tank_opacity    = 0.5
        rotor_opacity        = 0.6
        boom_opacity         = 1.0
        cargo_bay_opacity    = 0.6
        battery_opacity      = 1.0
        landing_gear_opacity = 1.0
        cabin_opacity        = 0.75
        systems_opacity      = 0.8
        lopa_opacity         = 1.0
        number_of_airfoil_points = 101
        tessellation         = 96

        fuel_tank_rgb_color    = mcolors.to_rgb(fuel_tank_color)
        wing_rgb_color         = mcolors.to_rgb(wing_color)
        fuselage_rgb_color     = mcolors.to_rgb(fuselage_color)
        nacelle_rgb_color      = mcolors.to_rgb(nacelle_color)
        propulsor_rgb_color    = mcolors.to_rgb(propulsor_color)
        rotor_rgb_color        = mcolors.to_rgb(rotor_color)
        boom_rgb_color         = mcolors.to_rgb(boom_color)
        cargo_bay_rgb_color    = mcolors.to_rgb(cargo_bay_color)
        battery_rgb_color      = mcolors.to_rgb(battery_color)
        landing_gear_rgb_color = mcolors.to_rgb(landing_gear_color)
        cabin_rgb_color        = mcolors.to_rgb(cabin_color)
        system_rgb_color       = mcolors.to_rgb(systems_color)

        # -------------------------------------------------------------------------
        # Run Geoemtry Analysis Functions
        # -------------------------------------------------------------------------
        for wing in geometry.wings:
            if isinstance(wing, RCAIDE.Library.Components.Wings.Blended_Wing_Body):
                wing_planform(wing)
                if len(wing.cabins) > 0:
                    compute_layout_of_passenger_accommodations(wing)
            else:
                wing_planform(wing)

        if self._show_fuel_tanks:
            compute_fuel_volume(geometry)

        for fuselage in geometry.fuselages:
            if len(fuselage.cabins) > 0:
                compute_layout_of_passenger_accommodations(fuselage)
            fuselage_planform(fuselage)
    
        # -------------------------------------------------------------------------  
        # Plot wings
        # -------------------------------------------------------------------------
        for wing in geometry.wings:
            first_actor = len(self.wing_actors)
            GEOM = generate_3d_wing_points(wing, number_of_airfoil_points, plot_centerline=False)
            make_object(self.plotter, self.wing_actors, GEOM, wing_rgb_color, wing_opacity)
            if wing.yz_plane_symmetric:
                GEOM.PTS[:, :, 0] = -GEOM.PTS[:, :, 0]
                make_object(self.plotter, self.wing_actors, GEOM, wing_rgb_color, wing_opacity)
            if wing.xz_plane_symmetric:
                GEOM.PTS[:, :, 1] = -GEOM.PTS[:, :, 1]
                make_object(self.plotter, self.wing_actors, GEOM, wing_rgb_color, wing_opacity)
            if wing.xy_plane_symmetric:
                GEOM.PTS[:, :, 2] = -GEOM.PTS[:, :, 2]
                make_object(self.plotter, self.wing_actors, GEOM, wing_rgb_color, wing_opacity)
            if main_wing_actors is not None and wing.tag == "main_wing":
                main_wing_actors.extend(self.wing_actors[first_actor:])
            if isinstance(wing, RCAIDE.Library.Components.Wings.Blended_Wing_Body):
                if self._show_lopa:
                    if len(wing.cabins) > 0 and len(list(wing.cabins.values())[0].segments_bounding_cabin) > 1:
                        lopa_geom = generate_3d_lopa_points(wing)
                        add_lopa_seats(self.plotter, lopa_geom, lopa_opacity)
                if len(wing.cabins) > 0:
                    GEOM = generate_3d_cabin_points(wing, number_of_airfoil_points, plot_centerline=False)
                    make_object(self.plotter, self.cabin_actors, GEOM, cabin_rgb_color, cabin_opacity)
                    GEOM.PTS[:, :, 1] = -GEOM.PTS[:, :, 1]
                    make_object(self.plotter, self.cabin_actors, GEOM, cabin_rgb_color, cabin_opacity)

        # -------------------------------------------------------------------------
        # Plot fuselage
        # -------------------------------------------------------------------------
        for fuselage in geometry.fuselages:
            GEOM = generate_3d_fuselage_points(fuselage, tessellation)
            make_object(self.plotter, self.fuselage_actors, GEOM, fuselage_rgb_color, fuselage_opacity)
            if len(fuselage.cabins) > 0 and len(list(fuselage.cabins.values())[0].segments_bounding_cabin) > 1:
                GEOM = generate_3d_cabin_points(fuselage, number_of_airfoil_points, plot_centerline=False)
                make_object(self.plotter, self.cabin_actors, GEOM, cabin_rgb_color, cabin_opacity)
            if self._show_lopa:
                lopa_geom = generate_3d_lopa_points(fuselage)
                add_lopa_seats(self.plotter, lopa_geom, lopa_opacity)

        # -------------------------------------------------------------------------
        # Plot cargo bays
        # -------------------------------------------------------------------------
        if self._show_cargo_bays:
            for cargo_bay in geometry.cargo_bays:
                GEOM = generate_3d_cargo_bay_points(cargo_bay)
                make_object(self.plotter, self.cargo_bay_actors, GEOM, cargo_bay_rgb_color, cargo_bay_opacity)

        # -------------------------------------------------------------------------
        # Plot boom
        # -------------------------------------------------------------------------
        for boom in geometry.booms:
            GEOM = generate_3d_fuselage_points(boom, tessellation)
            make_object(self.plotter, self.boom_actors, GEOM, boom_rgb_color, boom_opacity)
    
        # -------------------------------------------------------------------------
        # Plot systems — check both vehicle-level and per-network containers
        # -------------------------------------------------------------------------
        _all_systems = list(geometry.systems) + [s for net in geometry.networks for s in net.systems]
        for system in _all_systems:
            if isinstance(system, Component):
                GEOM = generate_3d_cuboid_points(system)
                make_object(self.plotter, self.system_actors, GEOM, system_rgb_color, systems_opacity)

        # -------------------------------------------------------------------------
        # Plot landing gear
        # -------------------------------------------------------------------------
        for landing_gear in geometry.landing_gears:
            N_t = landing_gear.number_of_gear_types_in_tandem
            N_w = landing_gear.number_of_wheels_in_gear_type
            D            = landing_gear.tire_diameter
            d            = landing_gear.rim_diameter
            w            = landing_gear.tire_width
            strut_length = landing_gear.strut_length
            gear_origin  = landing_gear.origin[0]

            longitudinal_spacing = landing_gear.longitudinal_wheel_spacing * (N_t - 1) if N_t > 1 else 0
            total_wheel_x_span   = D * (N_t - 1) + longitudinal_spacing
            wheel_x_offsets      = np.linspace(-total_wheel_x_span / 2, total_wheel_x_span / 2, N_t) if N_t > 1 else np.array([0.0])

            total_wheel_y_span   = w * (N_w - 1) + landing_gear.lateral_wheel_spacing * (N_w - 1) if N_w > 1 else 0
            wheel_y_offsets      = np.linspace(-total_wheel_y_span / 2, total_wheel_y_span / 2, N_w) if N_w > 1 else np.array([0.0])

            for i in range(N_t):
                for j in range(N_w):
                    wheel_origin = [
                        gear_origin[0] + wheel_x_offsets[i],
                        gear_origin[1] + wheel_y_offsets[j],
                        gear_origin[2] - strut_length,
                    ]
                    pts = generate_3d_torus_points(wheel_origin, D, d, w, tessellation=24)
                    make_pts_object(self.plotter, self.landing_gear_actors, pts, landing_gear_rgb_color, landing_gear_opacity)
                    if landing_gear.xz_plane_symmetric:
                        wheel_origin[1] = -wheel_origin[1]
                        pts = generate_3d_torus_points(wheel_origin, D, d, w, tessellation=24)
                        make_pts_object(self.plotter, self.landing_gear_actors, pts, landing_gear_rgb_color, landing_gear_opacity)

        # -------------------------------------------------------------------------
        # Plot top-level nacelles (not attached to a propulsor)
        # -------------------------------------------------------------------------
        for nacelle in geometry.nacelles:
            if type(nacelle) == RCAIDE.Library.Components.Nacelles.Stack_Nacelle:
                GEOM = generate_3d_stack_nacelle_points(nacelle, tessellation=tessellation, number_of_airfoil_points=number_of_airfoil_points)
            elif type(nacelle) == RCAIDE.Library.Components.Nacelles.Body_of_Revolution_Nacelle:
                GEOM = generate_3d_BOR_nacelle_points(nacelle, tessellation=tessellation, number_of_airfoil_points=number_of_airfoil_points)
            else:
                GEOM = generate_3d_basic_nacelle_points(nacelle, tessellation=tessellation, number_of_airfoil_points=number_of_airfoil_points)
            make_object(self.plotter, self.nacelle_actors, GEOM, nacelle_rgb_color, nacelle_opacity)

        # -------------------------------------------------------------------------
        # Plot Nacelles, Rotors and Fuel Tanks (network-attached)
        # -------------------------------------------------------------------------
        for network in geometry.networks:
            for propulsor in network.propulsors:   

                if isinstance(propulsor, (RCAIDE.Library.Components.Powertrain.Propulsors.Turbofan,
                                        RCAIDE.Library.Components.Powertrain.Propulsors.Turbojet,
                                        RCAIDE.Library.Components.Powertrain.Propulsors.Turboprop)):
                    try:
                        if propulsor.length > 0 and propulsor.diameter > 0:
                            GEOM = generate_3d_propulsor_points(propulsor, tessellation)
                            make_object(self.plotter, self.propulsor_actors, GEOM, propulsor_rgb_color, propulsor_opacity)
                    except Exception:
                        pass

                if getattr(propulsor, "nacelle", None) is not None: 
                    if propulsor.nacelle !=  None: 
                        
                        if type(propulsor.nacelle) == RCAIDE.Library.Components.Nacelles.Stack_Nacelle: 
                            GEOM = generate_3d_stack_nacelle_points(propulsor.nacelle,tessellation = tessellation,number_of_airfoil_points = number_of_airfoil_points)
                        elif type(propulsor.nacelle) == RCAIDE.Library.Components.Nacelles.Body_of_Revolution_Nacelle: 
                            GEOM = generate_3d_BOR_nacelle_points(propulsor.nacelle,tessellation = tessellation,number_of_airfoil_points = number_of_airfoil_points)
                        else:
                            GEOM= generate_3d_basic_nacelle_points(propulsor.nacelle,tessellation = tessellation,number_of_airfoil_points = number_of_airfoil_points)
                        make_object(self.plotter,self.nacelle_actors,  GEOM, nacelle_rgb_color,nacelle_opacity)
                        
                if 'rotor' in propulsor:
                    rot   = propulsor.rotor
                    rot_x = rot.orientation_euler_angles[0]
                    rot_y = rot.orientation_euler_angles[1]
                    rot_z = rot.orientation_euler_angles[2]
                    num_B = int(rot.number_of_blades)
                    if rot.radius_distribution is None:
                        make_actuator_disc(self.plotter, rot.hub_radius, rot.tip_radius, rot.origin, rot_x, rot_y, rot_z, rotor_rgb_color, rotor_opacity)
                    else:
                        rot_y += np.pi / 2
                        dim = len(rot.radius_distribution)
                        for i in range(num_B):
                            GEOM = generate_3d_blade_points(rot, number_of_airfoil_points, dim, i)
                            make_object(self.plotter, self.propulsor_actors, GEOM, rotor_rgb_color, rotor_opacity)

                if 'propeller' in propulsor:
                    prop  = propulsor.propeller
                    rot_x = prop.orientation_euler_angles[0]
                    rot_y = prop.orientation_euler_angles[1]
                    rot_z = prop.orientation_euler_angles[2]
                    num_B = int(prop.number_of_blades)
                    if prop.radius_distribution is None:
                        make_actuator_disc(self.plotter, prop.hub_radius, prop.tip_radius, prop.origin, rot_x, rot_y, rot_z, rotor_rgb_color, rotor_opacity)
                    else:
                        dim = len(prop.radius_distribution)
                        for i in range(num_B):
                            GEOM = generate_3d_blade_points(prop, number_of_airfoil_points, dim, i)
                            make_object(self.plotter, self.propulsor_actors, GEOM, rotor_rgb_color, rotor_opacity)
    
            if self._show_fuel_tanks:
                _Cryo        = RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank
                _NonIntegral = RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Non_Integral_Tank
                _Integral    = RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Integral_Tank
                fuel_lines = getattr(network, "fuel_lines", None)
                if fuel_lines is None:
                    tank_groups = (tuple(
                        source for source in getattr(network, "sources", ())
                        if isinstance(source, (_Integral, _NonIntegral))
                    ),)
                else:
                    tank_groups = (fuel_line.fuel_tanks for fuel_line in fuel_lines)
                for fuel_tanks in tank_groups:
                    for fuel_tank in fuel_tanks:
                        if fuel_tank.wing_tag is not None:
                            wing = geometry.wings[fuel_tank.wing_tag]

                            if issubclass(type(fuel_tank), _NonIntegral):
                                if issubclass(type(fuel_tank), _Cryo) and getattr(fuel_tank, 'geometry_type', None) == 'conformal' and getattr(fuel_tank, 'transverse_tank', False):
                                    seg_bounds = fuel_tank.transverse_tank_chord_bounds
                                    GEOM = generate_aft_integral_wing_tank_points(wing, 5, seg_bounds, fuel_tank)
                                    make_object(self.plotter, self.fuel_tank_actors, GEOM, fuel_tank_rgb_color, fuel_tank_opacity)
                                elif issubclass(type(fuel_tank), _Cryo) and getattr(fuel_tank, 'geometry_type', None) == 'conformal':
                                    seg_bounds = fuel_tank.segments_bounding_tank
                                    GEOM = generate_integral_wing_tank_points(wing, number_of_airfoil_points, seg_bounds, fuel_tank)
                                    make_object(self.plotter, self.fuel_tank_actors, GEOM, fuel_tank_rgb_color, fuel_tank_opacity)
                                    if wing.xz_plane_symmetric:
                                        GEOM.PTS[:, :, 1] = -GEOM.PTS[:, :, 1]
                                        make_object(self.plotter, self.fuel_tank_actors, GEOM, fuel_tank_rgb_color, fuel_tank_opacity)
                                else:
                                    GEOM = generate_non_integral_fuel_tank_points(fuel_tank, tessellation)
                                    make_object(self.plotter, self.fuel_tank_actors, GEOM, fuel_tank_rgb_color, fuel_tank_opacity)
                                    if wing.xz_plane_symmetric:
                                        GEOM.PTS[:, :, 1] = -GEOM.PTS[:, :, 1]
                                        make_object(self.plotter, self.fuel_tank_actors, GEOM, fuel_tank_rgb_color, fuel_tank_opacity)

                            if type(fuel_tank) == _Integral:
                                seg_bounds = fuel_tank.segments_bounding_tank
                                GEOM = generate_integral_wing_tank_points(wing, number_of_airfoil_points, seg_bounds, fuel_tank, plot_centerline=False)
                                make_object(self.plotter, self.fuel_tank_actors, GEOM, fuel_tank_rgb_color, fuel_tank_opacity)
                                if wing.xz_plane_symmetric:
                                    GEOM.PTS[:, :, 1] = -GEOM.PTS[:, :, 1]
                                    make_object(self.plotter, self.fuel_tank_actors, GEOM, fuel_tank_rgb_color, fuel_tank_opacity)

                        elif fuel_tank.fuselage_tag is not None:
                            fuselage = geometry.fuselages[fuel_tank.fuselage_tag]
                            if type(fuel_tank) == _Integral:
                                seg_bounds = fuel_tank.segments_bounding_tank
                                GEOM = generate_integral_fuel_tank_points(fuselage, fuel_tank, seg_bounds, tessellation)
                                make_object(self.plotter, self.fuel_tank_actors, GEOM, fuel_tank_rgb_color, fuel_tank_opacity)

                        elif issubclass(type(fuel_tank), _NonIntegral):
                            GEOM = generate_non_integral_fuel_tank_points(fuel_tank, tessellation)
                            make_object(self.plotter, self.fuel_tank_actors, GEOM, fuel_tank_rgb_color, fuel_tank_opacity)

            for bus in getattr(network, "busses", ()):
                for battery in bus.battery_modules:
                    GEOM = generate_3d_cuboid_points(battery)
                    make_object(self.plotter, self.system_actors, GEOM, battery_rgb_color, battery_opacity)

    def update_toolbar(self):
        self.zoom_out_button.clicked.connect(self.zoom_out)
        self.zoom_in_button.clicked.connect(self.zoom_in)
        self.pan_button.clicked.connect(self.enable_pan_mode)
        self.front_button.clicked.connect(self.front_function)
        self.top_button.clicked.connect(self.top_function)
        self.side_button.clicked.connect(self.side_function)
        self.isometric_button.clicked.connect(self.isometric_function)        
        
    def update_layout(self):
        if not self._start_interactor or (
            not self.morph_button.isChecked() and not self._aircraft_actors
        ):
            self.run_solve()

    def shutdown_vtk(self):
        self.plotter.close()

    plot_options = {
        "Pre Built": [
            "Concorde",
        ],
    }
def get_widget() -> QWidget:
    return VisualizeGeometryWidget()

def _add_mesh(plotter, actor_group, mesh, rgb_color, opacity):
    bright = tuple(min(1.0, c * 1.2) for c in rgb_color)
    actor = plotter.add_mesh(mesh, color=bright, opacity=opacity,
                             show_scalar_bar=False, smooth_shading=True)
    prop = actor.GetProperty()
    prop.SetDiffuse(0.8)
    prop.SetAmbient(0.4)
    prop.SetSpecular(0.3)
    prop.SetSpecularPower(20)
    actor_group.append(actor)
    return

def make_object(plotter, actor_group, GEOM, rgb_color, opacity):
    _add_mesh(plotter, actor_group, generate_vtk_object(GEOM.PTS), rgb_color, opacity)

def make_pts_object(plotter, actor_group, pts, rgb_color, opacity):
    _add_mesh(plotter, actor_group, generate_vtk_object(pts), rgb_color, opacity)

def make_actuator_disc(plotter, inner_radius, outer_radius, origin, rot_x, rot_y, rot_z, rgb_color, opacity):
    disc = pv.Disc(
        center=(0, 0, 0),
        normal=(1, 0, 0),
        inner=inner_radius,
        outer=outer_radius,
        r_res=50,
        c_res=50,
    )
    disc.rotate_x(rot_x / Units.degrees, inplace=True)
    disc.rotate_y(rot_y / Units.degrees, inplace=True)
    disc.rotate_z(rot_z / Units.degrees, inplace=True)
    disc.translate([origin[0][0], origin[0][1], origin[0][2]], inplace=True)

    actor = plotter.add_mesh(disc, color=rgb_color, opacity=opacity, show_scalar_bar=False)
    prop = actor.GetProperty()
    prop.SetDiffuse(1.0)
    prop.SetSpecular(0.0)
    return

# ---------------------------------------
# Load Visualize Geometry feature plugins
# ---------------------------------------

from tabs.visualize_geometry.features import camera
from tabs.visualize_geometry.features import grid
from tabs.visualize_geometry.features import axes_gizmo
from tabs.visualize_geometry.features import background
from tabs.visualize_geometry.features import blueprint
from tabs.visualize_geometry.features import measurement
from tabs.visualize_geometry.features import screenshot
from tabs.visualize_geometry.features import drag_aircraft
