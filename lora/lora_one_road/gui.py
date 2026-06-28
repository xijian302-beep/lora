from __future__ import annotations

import json
import os
import shutil
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from lora_one_road.logger import setup_logging
from lora_one_road.modules.captioner import caption_project_images, split_tags
from lora_one_road.modules.cleaner import clean_project_images
from lora_one_road.modules.deduper import dedupe_project_images
from lora_one_road.modules.reporter import generate_project_report
from lora_one_road.modules.sampler import generate_sample_config, list_checkpoints, run_sampling
from lora_one_road.modules.scanner import scan_project_images
from lora_one_road.modules.trainer_config import generate_training_config
from lora_one_road.modules.trainer_runner import run_training
from lora_one_road.modules.validator import validate_project
from lora_one_road.project import ProjectState, create_project, load_project
from lora_one_road.utils.panel_utils import list_supported_images


def _open_path(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(str(path))
    os.startfile(str(path))  # type: ignore[attr-defined]


class LoraOneRoadApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("LoraOneRoad")
        self.geometry("1180x760")
        self.minsize(980, 620)
        self.project: ProjectState | None = None
        self.status = tk.StringVar(value="No project loaded")
        self._build_style()
        self._build_shell()
        self._build_pages()

    def _build_style(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 13, "bold"))
        style.configure("Small.TLabel", foreground="#555")
        style.configure("Accent.TButton", padding=(10, 4))

    def _build_shell(self) -> None:
        top = ttk.Frame(self, padding=(12, 10, 12, 6))
        top.pack(fill="x")
        ttk.Label(top, text="LoraOneRoad", style="Title.TLabel").pack(side="left")
        ttk.Label(top, textvariable=self.status, style="Small.TLabel").pack(side="left", padx=(16, 0))
        ttk.Button(top, text="Open Project", command=self.open_project_dialog).pack(side="right")
        ttk.Button(top, text="Validate", command=self.validate_current_project).pack(side="right", padx=(0, 8))
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        bottom = ttk.Frame(self, padding=(12, 0, 12, 8))
        bottom.pack(fill="x")
        self.output = tk.Text(bottom, height=5, wrap="word")
        self.output.pack(side="left", fill="both", expand=True)
        yscroll = ttk.Scrollbar(bottom, orient="vertical", command=self.output.yview)
        yscroll.pack(side="right", fill="y")
        self.output.configure(yscrollcommand=yscroll.set)

    def _build_pages(self) -> None:
        self.project_page = ProjectPage(self.notebook, self)
        self.clean_page = CleanResultsPage(self.notebook, self)
        self.caption_page = CaptionPage(self.notebook, self)
        self.config_page = TrainingConfigPage(self.notebook, self)
        self.train_page = TrainingLogPage(self.notebook, self)
        self.sample_page = SampleComparePage(self.notebook, self)
        self.export_page = ExportPage(self.notebook, self)
        self.notebook.add(self.project_page, text="Create Project")
        self.notebook.add(self.clean_page, text="Clean Results")
        self.notebook.add(self.caption_page, text="Captions")
        self.notebook.add(self.config_page, text="Training Config")
        self.notebook.add(self.train_page, text="Training Log")
        self.notebook.add(self.sample_page, text="Samples")
        self.notebook.add(self.export_page, text="Export LoRA")

    def log(self, message: str) -> None:
        self.output.insert("end", message.rstrip() + "\n")
        self.output.see("end")
        self.update_idletasks()

    def set_project(self, project: ProjectState) -> None:
        self.project = project
        setup_logging(project.project_dir / "logs")
        self.status.set(f"{project.project_name}  |  {project.project_dir}")
        self.log(f"Loaded project: {project.project_dir}")
        for page in [
            self.project_page,
            self.clean_page,
            self.caption_page,
            self.config_page,
            self.train_page,
            self.sample_page,
            self.export_page,
        ]:
            page.refresh()

    def require_project(self) -> ProjectState | None:
        if self.project is None:
            messagebox.showwarning("Project required", "Open or create a project first.")
            return None
        self.project = load_project(self.project.project_dir)
        return self.project

    def open_project_dialog(self) -> None:
        path = filedialog.askdirectory(title="Select LoraOneRoad project")
        if not path:
            return
        try:
            self.set_project(load_project(Path(path)))
        except Exception as exc:
            messagebox.showerror("Open failed", str(exc))

    def run_background(self, label: str, func: Callable[[], Any], after: Callable[[Any], None] | None = None) -> None:
        def worker() -> None:
            try:
                self.after(0, lambda: self.log(f"Started: {label}"))
                result = func()
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror(label, str(exc)))
                self.after(0, lambda: self.log(f"Failed: {label}: {exc}"))
                return
            self.after(0, lambda: self.log(f"Finished: {label}"))
            if after is not None:
                self.after(0, lambda: after(result))

        threading.Thread(target=worker, daemon=True).start()

    def validate_current_project(self) -> None:
        project = self.require_project()
        if project is None:
            return
        result = validate_project(project.project_dir)
        self.log("\n".join(result.format_lines()))
        self.log(f"Summary: PASS/WARN/FAIL = {len(result.items) - result.warn_count - result.fail_count}/{result.warn_count}/{result.fail_count}")


class BasePage(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, app: LoraOneRoadApp) -> None:
        super().__init__(parent, padding=12)
        self.app = app

    def refresh(self) -> None:
        pass

    def project(self) -> ProjectState | None:
        return self.app.require_project()


class ProjectPage(BasePage):
    def __init__(self, parent: ttk.Notebook, app: LoraOneRoadApp) -> None:
        super().__init__(parent, app)
        self.project_name = tk.StringVar()
        self.input_dir = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.summary = tk.StringVar(value="")
        form = ttk.Frame(self)
        form.pack(fill="x")
        self._row(form, 0, "Project name", self.project_name)
        self._path_row(form, 1, "Input images", self.input_dir)
        self._path_row(form, 2, "Output parent", self.output_dir)
        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=10)
        ttk.Button(actions, text="Create", command=self.create_project).pack(side="left")
        ttk.Button(actions, text="Scan", command=self.scan).pack(side="left", padx=6)
        ttk.Button(actions, text="Clean", command=self.clean).pack(side="left", padx=6)
        ttk.Button(actions, text="Dedupe", command=self.dedupe).pack(side="left", padx=6)
        ttk.Button(actions, text="Open Folder", command=self.open_folder).pack(side="right")
        ttk.Label(self, textvariable=self.summary, justify="left").pack(fill="x", pady=(12, 0))

    def _row(self, parent: ttk.Frame, row: int, label: str, variable: tk.StringVar) -> None:
        ttk.Label(parent, text=label, width=16).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=4)
        parent.columnconfigure(1, weight=1)

    def _path_row(self, parent: ttk.Frame, row: int, label: str, variable: tk.StringVar) -> None:
        self._row(parent, row, label, variable)
        ttk.Button(parent, text="Browse", command=lambda: self._browse(variable)).grid(row=row, column=2, padx=(6, 0))

    def _browse(self, variable: tk.StringVar) -> None:
        path = filedialog.askdirectory()
        if path:
            variable.set(path)

    def create_project(self) -> None:
        try:
            project = create_project(self.project_name.get(), Path(self.input_dir.get()), Path(self.output_dir.get()), train_type="character", base_model_type="sdxl")
            self.app.set_project(project)
        except Exception as exc:
            messagebox.showerror("Create failed", str(exc))

    def scan(self) -> None:
        project = self.project()
        if project:
            self.app.run_background("scan", lambda: scan_project_images(project), lambda _: self.app.set_project(load_project(project.project_dir)))

    def clean(self) -> None:
        project = self.project()
        if project:
            self.app.run_background("clean", lambda: clean_project_images(project), lambda _: self.app.set_project(load_project(project.project_dir)))

    def dedupe(self) -> None:
        project = self.project()
        if project:
            self.app.run_background("dedupe", lambda: dedupe_project_images(project), lambda _: self.app.set_project(load_project(project.project_dir)))

    def open_folder(self) -> None:
        project = self.project()
        if project:
            _open_path(project.project_dir)

    def refresh(self) -> None:
        project = self.app.project
        if not project:
            return
        self.project_name.set(project.project_name)
        self.input_dir.set(project.input_dir)
        self.output_dir.set(project.output_dir)
        self.summary.set(
            f"Stage: {project.current_stage}\n"
            f"Raw: {project.image_count_raw}    Clean: {project.image_count_clean}    Captioned: {project.image_count_captioned}\n"
            f"Trigger: {project.trigger_word or '-'}    Base model: {project.base_model_type}"
        )


class CleanResultsPage(BasePage):
    def __init__(self, parent: ttk.Notebook, app: LoraOneRoadApp) -> None:
        super().__init__(parent, app)
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Refresh", command=self.refresh).pack(side="left")
        ttk.Button(toolbar, text="Open Rejected", command=lambda: self.open_dir("rejected")).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Open Clean", command=lambda: self.open_dir("dataset_clean")).pack(side="left")
        self.tree = ttk.Treeview(self, columns=("value",), show="tree headings")
        self.tree.heading("#0", text="Item")
        self.tree.heading("value", text="Value")
        self.tree.pack(fill="both", expand=True, pady=(10, 0))

    def open_dir(self, relative: str) -> None:
        project = self.project()
        if project:
            _open_path(project.project_dir / relative)

    def refresh(self) -> None:
        project = self.app.project
        if not project:
            return
        self.tree.delete(*self.tree.get_children())
        report_path = project.project_dir / "report" / "clean_report.json"
        payload = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        rows = [
            ("raw images", project.image_count_raw),
            ("clean images", project.image_count_clean),
            ("rejected", json.dumps(project.rejected_counts, ensure_ascii=False)),
        ]
        for key, value in rows:
            self.tree.insert("", "end", text=key, values=(value,))
        rejected = payload.get("rejected_counts", {}) if isinstance(payload, dict) else {}
        parent = self.tree.insert("", "end", text="rejected_counts", values=("",))
        for key, value in rejected.items():
            self.tree.insert(parent, "end", text=str(key), values=(value,))


class CaptionPage(BasePage):
    def __init__(self, parent: ttk.Notebook, app: LoraOneRoadApp) -> None:
        super().__init__(parent, app)
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x")
        self.trigger_word = tk.StringVar()
        self.caption_mode = tk.StringVar(value="template")
        ttk.Label(toolbar, text="Trigger").pack(side="left")
        ttk.Entry(toolbar, textvariable=self.trigger_word, width=22).pack(side="left", padx=6)
        ttk.Combobox(toolbar, textvariable=self.caption_mode, values=["template", "filename", "sidecar", "wd14"], width=12, state="readonly").pack(side="left")
        ttk.Button(toolbar, text="Generate", command=self.generate).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Save Selected", command=self.save_selected).pack(side="left")
        ttk.Button(toolbar, text="Refresh", command=self.refresh).pack(side="left", padx=6)
        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, pady=(10, 0))
        self.tree = ttk.Treeview(body, columns=("caption",), show="headings", selectmode="browse")
        self.tree.heading("caption", text="Caption files")
        self.tree.bind("<<TreeviewSelect>>", lambda _event: self.load_selected_caption())
        body.add(self.tree, weight=1)
        editor_frame = ttk.Frame(body)
        self.caption_text = tk.Text(editor_frame, wrap="word")
        self.caption_text.pack(fill="both", expand=True)
        bulk = ttk.Frame(editor_frame)
        bulk.pack(fill="x", pady=(8, 0))
        self.append_tags = tk.StringVar()
        self.remove_tags = tk.StringVar()
        ttk.Entry(bulk, textvariable=self.append_tags).pack(side="left", fill="x", expand=True)
        ttk.Button(bulk, text="Append All", command=self.append_all).pack(side="left", padx=6)
        ttk.Entry(bulk, textvariable=self.remove_tags).pack(side="left", fill="x", expand=True)
        ttk.Button(bulk, text="Remove All", command=self.remove_all).pack(side="left", padx=6)
        body.add(editor_frame, weight=2)

    def _caption_files(self) -> list[Path]:
        project = self.app.project
        if not project:
            return []
        return sorted((project.project_dir / "dataset_captioned").glob("*.txt"))

    def refresh(self) -> None:
        project = self.app.project
        if not project:
            return
        self.trigger_word.set(project.trigger_word or project.project_name)
        self.tree.delete(*self.tree.get_children())
        for path in self._caption_files():
            self.tree.insert("", "end", iid=str(path), values=(path.name,))

    def load_selected_caption(self) -> None:
        selection = self.tree.selection()
        self.caption_text.delete("1.0", "end")
        if selection:
            path = Path(selection[0])
            self.caption_text.insert("1.0", path.read_text(encoding="utf-8"))

    def save_selected(self) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        Path(selection[0]).write_text(self.caption_text.get("1.0", "end").strip(), encoding="utf-8")
        self.app.log("Caption saved.")

    def generate(self) -> None:
        project = self.project()
        if not project:
            return
        self.app.run_background(
            "caption",
            lambda: caption_project_images(project, self.trigger_word.get(), project.train_type or "character", self.caption_mode.get()),  # type: ignore[arg-type]
            lambda _: self.app.set_project(load_project(project.project_dir)),
        )

    def append_all(self) -> None:
        tags = [tag for tag in split_tags(self.append_tags.get()) if tag]
        if not tags:
            return
        for path in self._caption_files():
            existing = split_tags(path.read_text(encoding="utf-8"))
            seen = {tag.casefold() for tag in existing}
            for tag in tags:
                if tag.casefold() not in seen:
                    existing.append(tag)
                    seen.add(tag.casefold())
            path.write_text(", ".join(existing), encoding="utf-8")
        self.refresh()

    def remove_all(self) -> None:
        remove = {tag.casefold() for tag in split_tags(self.remove_tags.get())}
        if not remove:
            return
        for path in self._caption_files():
            tags = [tag for tag in split_tags(path.read_text(encoding="utf-8")) if tag.casefold() not in remove]
            path.write_text(", ".join(tags), encoding="utf-8")
        self.refresh()


class TrainingConfigPage(BasePage):
    def __init__(self, parent: ttk.Notebook, app: LoraOneRoadApp) -> None:
        super().__init__(parent, app)
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x")
        self.preset = tk.StringVar(value="sdxl_character")
        self.base_model_path = tk.StringVar()
        self.output_name = tk.StringVar()
        ttk.Label(toolbar, text="Preset").pack(side="left")
        ttk.Combobox(toolbar, textvariable=self.preset, values=["sdxl_character", "sdxl_style", "sd15_character"], width=18).pack(side="left", padx=6)
        ttk.Entry(toolbar, textvariable=self.base_model_path).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(toolbar, text="Base Model", command=self.browse_model).pack(side="left")
        ttk.Entry(toolbar, textvariable=self.output_name, width=20).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Generate", command=self.generate).pack(side="left")
        self.text = tk.Text(self, wrap="none")
        self.text.pack(fill="both", expand=True, pady=(10, 0))

    def browse_model(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Model files", "*.safetensors *.ckpt *.pt"), ("All files", "*.*")])
        if path:
            self.base_model_path.set(path)

    def generate(self) -> None:
        project = self.project()
        if not project:
            return
        overrides = {"base_model_path": self.base_model_path.get() or None, "output_name": self.output_name.get() or None}
        result = generate_training_config(project, self.preset.get(), overrides=overrides)
        self.app.set_project(load_project(project.project_dir))
        self.refresh()
        self.app.log(f"Training config generated: {result.config_path}")

    def refresh(self) -> None:
        project = self.app.project
        if not project:
            return
        self.output_name.set(project.project_name)
        self.text.delete("1.0", "end")
        config = project.project_dir / "train_config" / "config.toml"
        command = project.project_dir / "train_config" / "train_command.txt"
        if config.exists():
            self.text.insert("end", config.read_text(encoding="utf-8"))
        if command.exists():
            self.text.insert("end", "\n# command\n" + command.read_text(encoding="utf-8"))


class TrainingLogPage(BasePage):
    def __init__(self, parent: ttk.Notebook, app: LoraOneRoadApp) -> None:
        super().__init__(parent, app)
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Dry Run", command=lambda: self.train(True)).pack(side="left")
        ttk.Button(toolbar, text="Execute", command=lambda: self.train(False)).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Refresh Log", command=self.refresh).pack(side="left")
        self.text = tk.Text(self, wrap="word")
        self.text.pack(fill="both", expand=True, pady=(10, 0))

    def train(self, dry_run: bool) -> None:
        project = self.project()
        if not project:
            return
        self.app.run_background(
            "train dry-run" if dry_run else "train",
            lambda: run_training(project, dry_run=dry_run, output_callback=self.app.log),
            lambda _: self.refresh(),
        )

    def refresh(self) -> None:
        project = self.app.project
        if not project:
            return
        self.text.delete("1.0", "end")
        log_path = project.project_dir / "logs" / "train.log"
        if log_path.exists():
            self.text.insert("1.0", log_path.read_text(encoding="utf-8", errors="replace")[-30000:])
        elif project.last_train_command:
            self.text.insert("1.0", project.last_train_command)


class SampleComparePage(BasePage):
    def __init__(self, parent: ttk.Notebook, app: LoraOneRoadApp) -> None:
        super().__init__(parent, app)
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x")
        self.base_model_type = tk.StringVar(value="illustrious")
        ttk.Combobox(toolbar, textvariable=self.base_model_type, values=["illustrious", "ill", "sdxl", "sd15"], width=14).pack(side="left")
        ttk.Button(toolbar, text="Make Config", command=self.make_config).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Dry Run", command=self.sample).pack(side="left")
        ttk.Button(toolbar, text="Report", command=self.report).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Open HTML", command=self.open_html).pack(side="right")
        self.tree = ttk.Treeview(self, columns=("value",), show="tree headings")
        self.tree.heading("#0", text="Sample")
        self.tree.heading("value", text="Value")
        self.tree.pack(fill="both", expand=True, pady=(10, 0))

    def make_config(self) -> None:
        project = self.project()
        if project:
            generate_sample_config(project, base_model_type=self.base_model_type.get(), backend="dry-run")
            self.app.set_project(load_project(project.project_dir))

    def sample(self) -> None:
        project = self.project()
        if project:
            run_sampling(project, backend="dry-run")
            self.refresh()

    def report(self) -> None:
        project = self.project()
        if project:
            generate_project_report(project)
            self.app.set_project(load_project(project.project_dir))

    def open_html(self) -> None:
        project = self.project()
        if project:
            _open_path(project.project_dir / "report" / "index.html")

    def refresh(self) -> None:
        project = self.app.project
        if not project:
            return
        self.tree.delete(*self.tree.get_children())
        for path in [project.project_dir / "report" / "sample_config.json", project.project_dir / "report" / "sampling_report.json"]:
            if path.exists():
                parent = self.tree.insert("", "end", text=path.name, values=(path.stat().st_size,))
                payload = json.loads(path.read_text(encoding="utf-8"))
                if path.name == "sample_config.json":
                    for prompt in payload.get("prompts", [])[:12]:
                        self.tree.insert(parent, "end", text=prompt.get("name", ""), values=(prompt.get("positive", ""),))
                else:
                    self.tree.insert(parent, "end", text="status", values=(payload.get("status", ""),))


class ExportPage(BasePage):
    def __init__(self, parent: ttk.Notebook, app: LoraOneRoadApp) -> None:
        super().__init__(parent, app)
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x")
        self.export_dir = tk.StringVar()
        ttk.Entry(toolbar, textvariable=self.export_dir).pack(side="left", fill="x", expand=True)
        ttk.Button(toolbar, text="Destination", command=self.browse).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Export Selected", command=self.export_selected).pack(side="left")
        ttk.Button(toolbar, text="Refresh", command=self.refresh).pack(side="left", padx=6)
        self.tree = ttk.Treeview(self, columns=("file", "size", "epoch"), show="headings", selectmode="extended")
        self.tree.heading("file", text="File")
        self.tree.heading("size", text="Size")
        self.tree.heading("epoch", text="Epoch")
        self.tree.pack(fill="both", expand=True, pady=(10, 0))

    def browse(self) -> None:
        path = filedialog.askdirectory()
        if path:
            self.export_dir.set(path)

    def refresh(self) -> None:
        project = self.app.project
        if not project:
            return
        self.tree.delete(*self.tree.get_children())
        for checkpoint in list_checkpoints(project):
            source = project.project_dir / checkpoint.path
            self.tree.insert("", "end", iid=str(source), values=(checkpoint.file_name or checkpoint.name, checkpoint.size_bytes, checkpoint.epoch if checkpoint.epoch else ""))

    def export_selected(self) -> None:
        project = self.project()
        if not project:
            return
        destination = Path(self.export_dir.get())
        if not destination:
            return
        destination.mkdir(parents=True, exist_ok=True)
        for item in self.tree.selection():
            source = Path(item)
            if source.exists():
                shutil.copy2(source, destination / source.name)
        usage = project.project_dir / "report" / "recommended_usage.txt"
        if usage.exists():
            shutil.copy2(usage, destination / usage.name)
        self.app.log(f"Exported to {destination}")


def main() -> None:
    app = LoraOneRoadApp()
    app.mainloop()


if __name__ == "__main__":
    main()
