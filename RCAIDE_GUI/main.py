
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QInputDialog, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QRadioButton, QSpinBox, QDoubleSpinBox,
    QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)
from PyQt6.QtGui import QAction, QDesktopServices, QIcon
from PyQt6.QtCore import QFileInfo, QProcess, QTimer, QUrl, Qt
from qt_material import apply_stylesheet
import rcaide_io
from tabs import *
from tabs.visualize_geometry import visualize_geometry
from utilities import APP_DATA

import sys
import os
import json
from pathlib import Path
from uuid import uuid4

_IMG = os.path.join(APP_DATA, "images")
_SETUP_FACTORIES = {
    "Vehicle Setup": geometry.get_widget,
    "Configurations": configurations.get_widget,
    "Analyses Setup": analysis.get_widget,
    "Mission Setup": mission.get_widget,
}
_PROJECT_FIELDS = (
    "vehicle", "rcaide_vehicle", "rcaide_configs", "propulsor_names", "config_data",
    "analysis_data", "rcaide_analyses", "mission_data", "rcaide_mission", "rcaide_results",
    "last_performance_result", "last_performance_label",
)

if sys.platform == "win32":
    import ctypes

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LEADS.RCAIDE.GUI")

class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self._vtk_shutdown = False
        self._layout_mission = None
        self._project_before_layout = None
        self._layout_setup_tick = None
        self._setup_stacks = {}
        self._layout_pages = {}
        self._layout_page_ticks = {}

        self.setWindowTitle("RCAIDE GUI")
        self.setWindowIcon(QIcon(os.path.join(_IMG, "logo.png")))

        menubar = self.menuBar()
        if menubar is None:
            return

        # File menu
        file_menu = menubar.addMenu("File")
        if file_menu is None:
            return

        load_action = QAction("Open RCAIDE JSON...", self)
        load_action.triggered.connect(self.load_all)

        save_action = QAction("Save RCAIDE JSON...", self)
        save_action.triggered.connect(self.save_all)

        import_vsp_action = QAction("Import VSP...", self)
        import_vsp_action.triggered.connect(self.import_vsp)

        export_vsp_action = QAction("Export VSP...", self)
        export_vsp_action.triggered.connect(self.export_vsp)

        file_menu.addAction(load_action)
        file_menu.addAction(save_action)
        file_menu.addSeparator()
        file_menu.addAction(import_vsp_action)
        file_menu.addAction(export_vsp_action)
        file_menu.addSeparator()
        quit_action = file_menu.addAction("Quit")
        quit_action.triggered.connect(QApplication.quit)

        tools_menu = menubar.addMenu("Tools")
        hwb_layout_action = tools_menu.addAction("737 - HWB - BWB Continuous Layout...")
        hwb_layout_action.triggered.connect(lambda: self.open_hwb_layout())
        original_hwb_action = tools_menu.addAction("737 - HWB - BWB (Original Three Engines)...")
        original_hwb_action.triggered.connect(lambda: self.open_hwb_layout(three_engine_bwb=True))
        evaluate_layout_action = tools_menu.addAction("Evaluate Current Layout (VLM)...")
        evaluate_layout_action.triggered.connect(self.evaluate_current_layout)
        mission_layout_action = tools_menu.addAction("Run Mission for Current Layout...")
        mission_layout_action.triggered.connect(self.run_current_layout_mission)
        morph_action = tools_menu.addAction("737 to BWB VLM Patch Preview...")
        morph_action.triggered.connect(self.open_morph_viewer)
        legacy_action = tools_menu.addAction("737 to BWB Legacy Fade Preview...")
        legacy_action.triggered.connect(self.open_legacy_morph_viewer)

        menubar.addMenu("Documentation")

        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.TabPosition.North)

        self.tabs.currentChanged.connect(self.on_tab_change)

        self.widgets = []
        self.widgets.append((home.get_widget(), "Home"))
        self.widgets.append((geometry.get_widget(), "Vehicle Setup"))
        self.geometry_view = visualize_geometry.get_widget()
        self.widgets.append((self.geometry_view, "Visualize Geometry"))
        self.widgets.append((configurations.get_widget(), "Configurations"))
        self.widgets.append((analysis.get_widget(), "Analyses Setup"))
        self.widgets.append((mission.get_widget(), "Mission Setup"))
        self.widgets.append((performance.get_widget(), "Performance"))
        self.mission_view = run_mission.get_widget()
        self.widgets.append((self.mission_view, "Run Mission"))
        self.results_view = results_viewer.get_widget()
        self.results_view.mission_plots_requested.connect(self.show_layout_mission_plots)
        self.widgets.append((self.results_view, "Results Viewer"))

        for widget, name in self.widgets:
            if name in _SETUP_FACTORIES:
                stack = QStackedWidget()
                stack.addWidget(widget)
                self._setup_stacks[name] = stack
                self.tabs.addTab(stack, name)
            else:
                self.tabs.addTab(widget, name)
            if name == "Run Mission":
                widget.layout_mission_handler = self._run_layout_from_solve_tab

        self._setup_timer = QTimer(self)
        self._setup_timer.setSingleShot(True)
        self._setup_timer.setInterval(180)
        self._setup_timer.timeout.connect(self._sync_layout_setup)
        self.geometry_view.layout_path_changed.connect(self._on_layout_path_changed)
        self.geometry_view.morph_slider.sliderPressed.connect(self._setup_timer.stop)
        self.geometry_view.morph_slider.valueChanged.connect(self._queue_layout_setup)
        self.geometry_view.morph_slider.sliderReleased.connect(self._queue_layout_setup)
        self.geometry_view.layout_mission_requested.connect(self.run_current_layout_mission)

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown_vtk)

        self.setCentralWidget(self.tabs)
        screen = QApplication.primaryScreen()
        if screen:
            ag = screen.availableGeometry()
            self.resize(min(1280, ag.width()), min(ag.height() - 30, 836))
        else:
            self.resize(1280, 836)
        self.setMinimumSize(700, 480)

    def on_tab_change(self, index: int):
        current_frame = self.tabs.currentWidget()
        if current_frame is self.mission_view and (
            self._has_mission_layout() or rcaide_io.rcaide_results is None
        ):
            self.mission_view.show_latest_layout_plots(self.results_view.latest_plottable_mission)
        if isinstance(current_frame, QStackedWidget):
            if self._project_before_layout is not None:
                self._sync_layout_setup()
                return
            current_frame = current_frame.currentWidget()
        if isinstance(current_frame, TabWidget):
            current_frame.update_layout()

    def _has_mission_layout(self):
        anchors = self.geometry_view._hwb_anchors
        return anchors is not None and len(anchors[2].networks.fuel.propulsors) == 2

    def _on_layout_path_changed(self):
        self._layout_setup_tick = None
        self._layout_page_ticks.clear()
        if self._has_mission_layout():
            if self._project_before_layout is None:
                self._project_before_layout = {key: getattr(rcaide_io, key) for key in _PROJECT_FIELDS}
            self._queue_layout_setup()
        else:
            self._restore_project_setup()

    def _queue_layout_setup(self):
        if self._has_mission_layout() and not self.geometry_view.morph_slider.isSliderDown():
            self._setup_timer.start()

    def _restore_project_setup(self):
        self._setup_timer.stop()
        if self._project_before_layout is None:
            return
        vars(rcaide_io).update(self._project_before_layout)
        self._project_before_layout = None
        self._layout_setup_tick = None
        for stack in self._setup_stacks.values():
            stack.setCurrentIndex(0)

    def _sync_layout_setup(self):
        if self._project_before_layout is None:
            return
        tick = self.geometry_view.morph_slider.value()
        if self._layout_setup_tick != tick:
            from tabs.visualize_geometry.hwb_layout_setup import build_layout_setup

            try:
                state = build_layout_setup(
                    self.geometry_view._hwb_anchors, self.geometry_view._aircraft_parts,
                    tick / 1000, self.geometry_airfoil_directory(),
                )
            except Exception as error:
                self.statusBar().showMessage(f"Could not prepare the {tick / 10:.1f}% layout: {error}", 10000)
                if self.tabs.tabText(self.tabs.currentIndex()) in _SETUP_FACTORIES:
                    self.tabs.setCurrentWidget(self.geometry_view)
                return
            vars(rcaide_io).update(state)
            self._layout_setup_tick = tick

        name = self.tabs.tabText(self.tabs.currentIndex())
        if name not in self._setup_stacks:
            return
        stack = self._setup_stacks[name]
        if name not in self._layout_pages:
            # The standard geometry page initializes shared document globals.
            current_state = {key: getattr(rcaide_io, key) for key in _PROJECT_FIELDS}
            try:
                page = _SETUP_FACTORIES[name]()
            finally:
                vars(rcaide_io).update(current_state)
            panel = QWidget()
            layout = QVBoxLayout(panel)
            banner = QLabel()
            banner.setStyleSheet("padding: 4px 8px; color: #9bd8ff;")
            layout.addWidget(banner)
            layout.addWidget(page, 1)
            stack.addWidget(panel)
            self._layout_pages[name] = panel, page, banner
            if name == "Vehicle Setup":
                page.generated_layout = True
                page.tree.itemClicked.connect(lambda *_: self._lock_generated_inputs(page))
        panel, page, banner = self._layout_pages[name]
        if self._layout_page_ticks.get(name) == tick:
            stack.setCurrentWidget(panel)
            return
        stack.setCurrentWidget(panel)
        banner.setText(f"{tick / 10:.1f}% continuous layout · Generated Mission inputs (read only)")
        if name == "Vehicle Setup":
            page.main_layout.setCurrentIndex(0)
            page.load_from_values()
        elif name == "Configurations":
            page.update_layout()
        elif name == "Analyses Setup":
            page.analysis_content.show_generated_analyses(rcaide_io.rcaide_mission.segments.climb.analyses)
        else:
            page.load_from_values(generated=True)
        self._lock_generated_inputs(page)
        self._layout_page_ticks[name] = tick

    @staticmethod
    def _lock_generated_inputs(page):
        for field in page.findChildren(QLineEdit):
            field.setReadOnly(True)
            field.setCursorPosition(0)
            if field.text():
                field.setToolTip(field.text())
        for field_type in (QComboBox, QCheckBox, QRadioButton, QSpinBox, QDoubleSpinBox):
            for field in page.findChildren(field_type):
                field.setEnabled(False)
        if isinstance(page, mission.MissionWidget):
            buttons = (page.add_segment_btn, page.save_btn, page.clear_btn, page.disable_btn)
        else:
            buttons = page.findChildren(QPushButton)
        for button in buttons:
            button.setEnabled(False)

    @staticmethod
    def geometry_airfoil_directory():
        return Path(__file__).resolve().parent.parent / ".acceptance" / "generated-airfoils"

    def _run_layout_from_solve_tab(self):
        if not self._has_mission_layout():
            return False
        self.run_current_layout_mission()
        return True

    def open_morph_viewer(self):
        if self.geometry_view._hwb_layout:
            self.geometry_view.clear_aircraft_morph()
        self.geometry_view.set_morph_preview(True)
        if self.geometry_view.morph_button.isChecked():
            self.tabs.setCurrentWidget(self.geometry_view)

    def open_hwb_layout(self, fraction=0.5, *, three_engine_bwb=False):
        self.tabs.setCurrentWidget(self.geometry_view)
        try:
            self.geometry_view.enable_hwb_layout(fraction, three_engine_bwb=three_engine_bwb)
        except Exception as error:
            QMessageBox.warning(self, "737 - HWB - BWB Continuous Layout", str(error))

    def open_legacy_morph_viewer(self):
        self.tabs.setCurrentWidget(self.geometry_view)
        try:
            self.geometry_view.enable_aircraft_morph(legacy_fade=True)
        except Exception as error:
            QMessageBox.warning(self, "Legacy Fade Preview", str(error))

    def evaluate_current_layout(self):
        title = "Continuous Layout VLM"
        if not self.geometry_view._hwb_layout:
            QMessageBox.warning(self, title, "Open a continuous layout and select a slider position first.")
            return
        mesh, accepted = QInputDialog.getItem(
            self, title, "VLM mesh at 3000 m and 150 m/s (spanwise × chordwise)",
            ("24×12", "32×16", "40×20"), 1, False,
        )
        if not accepted:
            return
        spanwise, chordwise = map(int, mesh.split("×"))
        directory = self.geometry_airfoil_directory()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            fraction, result = self.geometry_view.evaluate_hwb_layout(
                directory, spanwise=spanwise, chordwise=chordwise,
            )
        except Exception as error:
            QMessageBox.warning(self, title, str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        margin = result["static_margin_percent_mac"]
        margin_text = "undetermined" if margin is None else f"{margin:+.2f}% MAC"
        trim = result["trim"]
        status = "PASS" if trim["passed"] else "FAIL"
        QMessageBox.information(self, title, (
            f'{fraction:.1%} layout at {result["altitude_m"]:g} m and {result["speed_m_s"]:g} m/s\n'
            f'{mesh} VLM mesh at {result["alpha_deg"]:g}° angle of attack\n'
            f'CL {result["CLift"]:.5f}   CD induced {result["CDrag_induced"]:.5f}   CM {result["CM"]:+.5f}\n'
            f'Static margin {margin_text}\n\n'
            f'Level-flight trim {status}   α {trim["alpha_deg"]:.2f}°   pitch control {trim["pitch_control_deg"]:+.2f}°\n'
            f'Lift residual {trim["lift_residual_n"]:+.2f} N   pitch residual {trim["pitch_residual_nm"]:+.2f} N·m\n'
            'Scope: inviscid lifting surfaces, with conceptual mass and CG inputs.'
        ))

    def run_current_layout_mission(self):
        title = "Continuous Layout Mission"
        if self._layout_mission is not None:
            QMessageBox.information(self, title, "A continuous layout Mission is already running.")
            return
        anchors = self.geometry_view._hwb_anchors
        if anchors is None or len(anchors[2].networks.fuel.propulsors) != 2:
            QMessageBox.warning(self, title, "Open the twin-engine continuous layout and select a position.")
            return
        fraction = self.geometry_view.morph_slider.value() / 1000
        choice = QMessageBox.question(
            self, title,
            f"Run climb, cruise and descent for the {fraction:.1%} layout?\n\n"
            "Profile: 3,000 m altitude, 150 m/s cruise, 100 km cruise leg.\n"
            "Concept inputs: 10,000 kg payload, 8,000 kg initial fuel and two 737 reference engines.\n"
            "The run can take up to 10 minutes.",
        )
        if choice != QMessageBox.StandardButton.Yes:
            return
        root = Path(__file__).resolve().parent
        directory = (results_viewer.CONTINUOUS_LAYOUT_RESULTS / "mission-runs"
                     / f"{fraction:.3f}-{uuid4().hex[:8]}")
        process = QProcess(self)
        process.setWorkingDirectory(str(root))
        process.setProgram(sys.executable)
        process.setArguments([
            "-u", str(root / "scripts" / "evaluate_hwb_mission.py"),
            "--fraction", str(fraction), "--output", str(directory),
        ])
        self._layout_mission = process
        self.mission_view.solve_button.setEnabled(False)
        self.mission_view.show_layout_report({"fraction": fraction, "segments": {}}, running=True)
        self.tabs.setCurrentWidget(self.mission_view)
        self.statusBar().showMessage(f"Running native Mission for the {fraction:.1%} layout")
        report_path = directory / "mission.json"
        stage_timer = QTimer(process)

        def show_stage():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
            self.mission_view.show_layout_report(report, running=True)
            stage = report.get("active_segment")
            if stage:
                self.statusBar().showMessage(f"{fraction:.1%} layout — solving {stage}")

        stage_timer.timeout.connect(show_stage)

        def finished():
            if self._layout_mission is not process:
                return
            self._layout_mission = None
            self.mission_view.solve_button.setEnabled(True)
            stage_timer.stop()
            output = process.readAllStandardError()
            process.deleteLater()
            self.statusBar().clearMessage()
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                detail = bytes(output).decode("utf-8", errors="replace").strip()
                self.mission_view.mission_plot_status.setText(f"{fraction:.1%} layout · Mission failed.")
                QMessageBox.warning(self, title, f"Mission could not produce a report.\n{detail or error}")
                return

            status = report["status"]
            self.mission_view.show_layout_report(report)
            lines = [f"{fraction:.1%} layout   {status}"]
            details = []
            margins = []
            for name in ("climb", "cruise", "descent"):
                segment = report.get("segments", {}).get(name)
                state = segment["status"] if segment else "NOT RUN"
                if name == report.get("active_segment"):
                    state = status
                lines.append(f"{name.title()}   {state}")
                if segment:
                    residuals = segment["residuals"]
                    peak = {key: max((abs(value) for value in values if value is not None), default=None)
                            for key, values in residuals.items()}
                    residual_text = ", ".join(f"{key} = {value:.3g}" if value is not None else f"{key} = unavailable"
                                              for key, value in peak.items())
                    details.append(f"{name.title()} maximum absolute residuals: {residual_text}")
                    margins.extend(value for value in segment["static_margin_pct_mac"] if value is not None)
            if status == "PASS" and report.get("range_m") is not None and report.get("fuel_burn_kg") is not None:
                lines.append(f'\nMission range {report["range_m"] / 1000:.1f} km'
                             f'   Fuel burn {report["fuel_burn_kg"]:.1f} kg')
                if margins:
                    margin = min(margins)
                    lines.append(f'Minimum static margin {margin:+.2f}% MAC')
                    if margin <= 0:
                        lines.append("WARN: Nonpositive longitudinal static margin.")
            if report.get("error"):
                lines.append(f'\n{report["error"]}')

            dialog = QMessageBox(self)
            dialog.setWindowTitle(title)
            dialog.setText("\n".join(lines))
            if details:
                dialog.setDetailedText("\n".join(details))
            view_results = dialog.addButton("View in Results Viewer", QMessageBox.ButtonRole.ActionRole)
            open_results = dialog.addButton("Open results folder", QMessageBox.ButtonRole.ActionRole)
            dialog.addButton(QMessageBox.StandardButton.Close)
            self.results_view.refresh_from_values()
            dialog.exec()
            if dialog.clickedButton() is view_results:
                self.results_view.open_archived_mission(report_path)
                self.tabs.setCurrentWidget(self.results_view)
            elif dialog.clickedButton() is open_results:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

        process.finished.connect(finished)
        process.errorOccurred.connect(lambda error: finished() if error == QProcess.ProcessError.FailedToStart else None)
        stage_timer.start(2000)
        process.start()

    def show_layout_mission_plots(self, report):
        if self._layout_mission is None:
            self.mission_view.show_layout_report(report)
        self.tabs.setCurrentWidget(self.mission_view)

    def save_all(self):
        for widget, name in self.widgets:
            assert isinstance(widget, TabWidget)

        if self._has_mission_layout():
            from tabs.visualize_geometry.hwb_layout_path import PREVIEW_PATH, PREVIEW_VERSION

            json_data = json.dumps({"leads_morph_preview": {
                "version": PREVIEW_VERSION, "path": PREVIEW_PATH,
                "fraction": self.geometry_view.morph_slider.value() / 1000,
            }}, indent=4)
        else:
            json_data = rcaide_io.write_to_json()
        name      = QFileDialog.getSaveFileName(self, 'Save As', os.path.join(APP_DATA, "aircraft"), "JSON (*.json)")[0]

        if not name:
            return
        if not QFileInfo(name).suffix():
            name += ".json"

        with open(name, 'w') as f:
            f.write(json_data)
        if not self._has_mission_layout():
            rcaide_io.current_file_path = name

    def load_all(self):
        name = QFileDialog.getOpenFileName(self, 'Open File', os.path.join(APP_DATA, "aircraft"), "JSON (*.json)")[0]
        if not name:
            return
        self.load_file(name)

    def load_file(self, path):
        fraction = None
        try:
            with open(path, 'r', encoding='utf-8-sig') as f:
                data_str = f.read()
            document = json.loads(data_str)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Open RCAIDE JSON", str(error))
            return

        if isinstance(document, dict) and "leads_morph_preview" in document:
            preview = document["leads_morph_preview"]
            fraction = preview.get("fraction") if isinstance(preview, dict) else None
            from tabs.visualize_geometry.hwb_layout_path import PREVIEW_PATH, PREVIEW_VERSION
            if isinstance(preview, dict) and preview.get("version") == PREVIEW_VERSION:
                if (
                    preview.get("path") == PREVIEW_PATH
                    and type(fraction) in (int, float)
                    and 0 <= fraction <= 1
                ):
                    self.open_hwb_layout(fraction)
                else:
                    QMessageBox.warning(self, "Open LEADS Geometry Preview", "Invalid HWB layout preview.")
                return
            if (
                not isinstance(preview, dict)
                or preview.get("version") != 1
                or preview.get("path") != "737-to-bwb"
                or type(fraction) not in (float, int)
                or not 0 <= fraction <= 1
            ):
                QMessageBox.warning(
                    self, "Open LEADS Geometry Preview",
                    "Expected a version 1 737-to-BWB preview with a fraction from 0 to 1.",
                )
                return
            # Accept the original preview-only files as well as native vehicle files.
            if "rcaide_vehicle" not in document:
                self.geometry_view.clear_aircraft_morph()
                self.geometry_view.morph_slider.setValue(round(fraction * 1000))
                self.open_morph_viewer()
                return

        self.geometry_view.clear_aircraft_morph()
        rcaide_io.current_file_path = path
        rcaide_io.read_from_json(data_str, source_dir=os.path.dirname(os.path.abspath(path)))
        self._refresh_gui_after_load()
        if fraction is not None:
            self.geometry_view.morph_slider.setValue(round(fraction * 1000))
            try:
                self.geometry_view.enable_aircraft_morph()
            except Exception as error:
                self._go_to_geometry_visualization_tab()
                QMessageBox.warning(self, "737 to BWB Aircraft Preview", str(error))

    def import_vsp(self):
        try:
            import vsp  # noqa: F401
        except ImportError:
            try:
                import openvsp  # noqa: F401
            except ImportError:
                QMessageBox.warning(self, "OpenVSP Not Available",
                    "The openvsp Python package is not installed.\n"
                    "Install it with:  pip install openvsp")
                return

        from RCAIDE.Framework.External_Interfaces.OpenVSP.import_vsp_vehicle import import_vsp_vehicle

        path = QFileDialog.getOpenFileName(self, 'Import OpenVSP Model', '', "OpenVSP (*.vsp3)")[0]
        if not path:
            return

        try:
            imported_vehicle = import_vsp_vehicle(path)
        except Exception as exc:
            QMessageBox.critical(self, "VSP Import Failed", str(exc))
            return

        # Serialise through the same pipeline that read_from_json uses so all
        # type restoration and UI conversion runs identically to a normal load.
        import json as _json
        vehicle_dict = rcaide_io.make_json_safe(rcaide_io._build_dict_base_with_types(imported_vehicle))
        json_str = _json.dumps({
            "rcaide_vehicle": rcaide_io.add_default_unit_arguments(vehicle_dict),
            "config_data":    [],
            "analysis_data":  [],
            "mission_data":   [],
        })
        self.geometry_view.clear_aircraft_morph()
        rcaide_io.read_from_json(json_str, source_dir=os.path.dirname(os.path.abspath(path)))
        self._refresh_gui_after_load()

    def export_vsp(self):
        try:
            import vsp  # noqa: F401
        except ImportError:
            try:
                import openvsp  # noqa: F401
            except ImportError:
                QMessageBox.warning(self, "OpenVSP Not Available",
                    "The openvsp Python package is not installed.\n"
                    "Install it with:  pip install openvsp")
                return

        from RCAIDE.Framework.External_Interfaces.OpenVSP.export_vsp_vehicle import export_vsp_vehicle

        path = QFileDialog.getSaveFileName(self, 'Export OpenVSP Model', '', "OpenVSP (*.vsp3)")[0]
        if not path:
            return

        tag = path[:-5] if path.endswith('.vsp3') else path

        try:
            export_vsp_vehicle(rcaide_io.vehicle, tag)
        except Exception as exc:
            QMessageBox.critical(self, "VSP Export Failed", str(exc))

    def _refresh_gui_after_load(self):
        # Recreate geometry tab on each load so the component tree doesn't append duplicates across reloads
        for i, (widget, tab_name) in enumerate(self.widgets):
            if tab_name == "Vehicle Setup":
                loaded_geometry = rcaide_io.rcaide_vehicle
                loaded_vehicle  = rcaide_io.vehicle
                cleanup = getattr(widget, "_cleanup_preview", None)
                if callable(cleanup):
                    cleanup()
                stack = self._setup_stacks[tab_name]
                stack.removeWidget(widget)
                widget.deleteLater()
                new_widget = geometry.get_widget()
                rcaide_io.rcaide_vehicle = loaded_geometry
                rcaide_io.vehicle        = loaded_vehicle
                stack.insertWidget(0, new_widget)
                stack.setCurrentWidget(new_widget)
                self.widgets[i] = (new_widget, tab_name)
                break
        for widget, name in self.widgets:
            assert isinstance(widget, TabWidget)
            widget.load_from_values()
        self._go_to_geometry_visualization_tab()

    def _go_to_geometry_visualization_tab(self):
        self.geometry_view.clear_aircraft_morph()
        self.geometry_view.set_morph_preview(False, redraw=False)
        if self.tabs.currentWidget() is self.geometry_view:
            self.geometry_view.update_layout()
        else:
            self.tabs.setCurrentWidget(self.geometry_view)

    def shutdown_vtk(self):
        """Release every VTK context before Qt destroys native child windows."""
        if self._vtk_shutdown:
            return
        self._vtk_shutdown = True
        for widget in [*(widget for widget, _ in self.widgets),
                       *(page for _, page, _ in self._layout_pages.values())]:
            cleanup = getattr(widget, "_cleanup_preview", None)
            if callable(cleanup):
                cleanup()
            shutdown = getattr(widget, "shutdown_vtk", None)
            if callable(shutdown):
                shutdown()

    def closeEvent(self, event):
        if self._layout_mission is not None:
            self.statusBar().showMessage("The continuous layout Mission is running. The run will finish within 10 minutes.")
            event.ignore()
            return
        self.shutdown_vtk()
        super().closeEvent(event)

def main():
    if sys.platform.startswith("linux"):
        import ctypes.util
        if ctypes.util.find_library("EGL") is None:
            print(
                "Error: libEGL is not installed. PyQt6 requires it on Linux.\n"
                "Install it with:  sudo apt install libegl1\n"
                "(or the equivalent package for your distribution)",
                file=sys.stderr,
            )
            sys.exit(1)

    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(os.path.join(_IMG, "logo.png")))
    window = App()
    extra = {
        'density_scale': '-2',
        'delete': '#b0220c',
        'save': '#0291de',
        'menubar': '#021a32',
        'font_size': '15px'
    }
    apply_stylesheet(app, theme=os.path.join(APP_DATA, "style_sheets", "rcaide_dark_theme.xml"), extra=extra)
    custom_qss = app.styleSheet() + """
        QPushButton {
            border: 1px solid;
            border-radius: 4px;
            border-color: #ffffff;
        }
    """
    app.setStyleSheet(custom_qss)
    window.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
