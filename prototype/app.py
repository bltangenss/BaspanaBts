"""Local educational desktop app. Does not contact Predas or any remote API."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from model import FEATURES, load_model

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

LABELS = {
    "kk": {
        "title": "Жылжымайтын мүлік құнын болжау · MLP және DALE",
        "subtitle": "Оқу прототипі · California Housing · 1990 жылғы санақ аудандары",
        "estimate": "Болжам", "explain": "DALE түсіндірмесі", "experiment": "Эксперимент",
        "predict": "Болжау", "example": "Тест мысалын толтыру", "export": "Нәтижені сақтау",
        "empty": "Сипаттамаларды енгізіп, «Болжау» батырмасын басыңыз.",
        "scope": "Нәтиже — санақ ауданындағы тұрғын үйлер құнының медианасын бағалау (USD). Жеке пәтердің қазіргі нарықтық бағасы емес.",
        "global": "DALE — модельдің жаһандық әсері. Бұл жеке нысан бағасының бөлшектері немесе себеп-салдар дәлелі емес.",
        "missing": "Бос интервалдар бар: толық қисық көрсетілмейді. Жоқ дерек нөлмен алмастырылмайды.",
        "feature": "Белгі", "effect": "Орталықтандырылған әсер, USD", "counts": "Оқыту бақылаулары",
        "predicted": "Болжанған медианалық құн", "actual": "Мысалдағы тіркелген құн",
        "error": "Барлық 8 өріске шекті сан енгізіңіз. Оң мөлшерлер нөлден үлкен, ендік/бойлық рұқсат етілген аралықта болуы керек.",
        "ood": "Оқыту ауқымынан тыс белгілер: ", "saved": "Нәтиже сақталды.",
        "metric_note": "Бір рет бекітілген тест. R² — пайыздық дәлдік емес. DALE есептеуі болжамды өзгертпейді.",
        "support": "Оқыту ауқымы", "no_interval": "Жеке болжам үшін сенімділік аралығы есептелмеген.",
    },
    "ru": {
        "title": "Прогноз стоимости недвижимости · MLP и DALE",
        "subtitle": "Учебный прототип · California Housing · районы переписи 1990 года",
        "estimate": "Прогноз", "explain": "Объяснение DALE", "experiment": "Эксперимент",
        "predict": "Рассчитать", "example": "Заполнить тестовый пример", "export": "Сохранить результат",
        "empty": "Введите характеристики и нажмите «Рассчитать».",
        "scope": "Результат оценивает медианную стоимость жилья в районе переписи (USD). Это не текущая рыночная цена отдельной квартиры.",
        "global": "DALE показывает глобальный эффект модели. Это не слагаемые цены отдельного объекта и не доказательство причинности.",
        "missing": "Есть пустые интервалы: полная кривая не показана. Отсутствующие данные не заменяются нулём.",
        "feature": "Признак", "effect": "Центрированный эффект, USD", "counts": "Обучающие наблюдения",
        "predicted": "Прогноз медианной стоимости", "actual": "Наблюдаемая стоимость в примере",
        "error": "Заполните все 8 полей конечными числами. Количества должны быть положительными, широта и долгота — в допустимых пределах.",
        "ood": "За пределами обучающего диапазона: ", "saved": "Результат сохранён.",
        "metric_note": "Один фиксированный тест. R² не означает процентную точность. Расчёт DALE не меняет прогноз.",
        "support": "Обучающий диапазон", "no_interval": "Доверительный интервал отдельного прогноза не рассчитан.",
    },
}
FEATURE_LABELS = {
    "kk": ["Медианалық табыс, 10 000 USD", "Үйлердің медианалық жасы, жыл", "Бөлме / үй шаруашылығы", "Жатын бөлме / үй шаруашылығы", "Аудан халқы, адам", "Тұрғын / үй шаруашылығы", "Ендік, градус", "Бойлық, градус"],
    "ru": ["Медианный доход, 10 000 USD", "Медианный возраст домов, лет", "Комнат / домохозяйство", "Спален / домохозяйство", "Население района, чел.", "Жильцов / домохозяйство", "Широта, градусы", "Долгота, градусы"],
}


def validate_values(raw: list[str]) -> np.ndarray:
    if len(raw) != 8:
        raise ValueError("Exactly eight features are required")
    try:
        values = np.asarray([float(s.replace(",", ".")) for s in raw], dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("All features must be finite numbers") from None
    if not np.isfinite(values).all() or (values[:6] <= 0).any():
        raise ValueError("Invalid numeric feature")
    if not (-90 <= values[6] <= 90 and -180 <= values[7] <= 180):
        raise ValueError("Invalid geographic coordinate")
    return values.reshape(1, -1)


def read_json(name: str):
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


class CourseworkApp:
    def __init__(self, root: tk.Tk, language: str = "kk"):
        self.root = root
        self.language = tk.StringVar(value=language)
        self.fields = [tk.StringVar() for _ in FEATURES]
        self.last_result = None
        self.canvas = None
        self.predictor = load_model(ARTIFACTS / "model.pt")
        self.results = read_json("results.json")
        self.dale = read_json("dale.json")
        self.example = read_json("example_input.json")
        self.root.geometry("1120x820")
        self.root.minsize(940, 720)
        self.root.configure(bg="#f5f6f8")
        ttk.Style().theme_use("clam")
        ttk.Style().configure("TLabel", font=("Arial", 10))
        ttk.Style().configure("TButton", padding=7, font=("Arial", 10))
        self.build()

    @property
    def t(self):
        return LABELS[self.language.get()]

    def build(self):
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
        for child in self.root.winfo_children():
            child.destroy()
        self.root.title(self.t["title"])
        header = ttk.Frame(self.root, padding=(22, 18))
        header.pack(fill="x")
        ttk.Label(header, text=self.t["title"], font=("Arial", 17, "bold")).pack(side="left")
        language = ttk.Combobox(header, textvariable=self.language, values=["kk", "ru"], state="readonly", width=5)
        language.pack(side="right")
        language.bind("<<ComboboxSelected>>", lambda _: self.build())
        ttk.Label(self.root, text=self.t["subtitle"], padding=(22, 0, 22, 12)).pack(anchor="w")
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=22, pady=(0, 18))
        estimate, explain, experiment = [ttk.Frame(notebook, padding=18) for _ in range(3)]
        for frame, key in zip([estimate, explain, experiment], ["estimate", "explain", "experiment"]):
            notebook.add(frame, text=self.t[key])
        ttk.Label(estimate, text=self.t["scope"], wraplength=990).pack(anchor="w", pady=(0, 14))
        form = ttk.Frame(estimate)
        form.pack(fill="x")
        for index, feature in enumerate(FEATURES):
            row, group = index % 4, index // 4
            box = ttk.Frame(form, padding=(0, 0, 24, 12))
            box.grid(row=row, column=group, sticky="ew")
            ttk.Label(box, text=FEATURE_LABELS[self.language.get()][index]).pack(anchor="w")
            ttk.Label(box, text=feature, foreground="#586372", font=("Arial", 9)).pack(anchor="w")
            entry = ttk.Entry(box, textvariable=self.fields[index], font=("Arial", 12))
            entry.pack(fill="x", pady=(4, 0))
            entry.bind("<Return>", lambda _: self.predict())
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)
        buttons = ttk.Frame(estimate)
        buttons.pack(fill="x", pady=(3, 12))
        ttk.Button(buttons, text=self.t["example"], command=self.fill_example).pack(side="left")
        ttk.Button(buttons, text=self.t["predict"], command=self.predict).pack(side="left", padx=8)
        ttk.Button(buttons, text=self.t["export"], command=self.export).pack(side="right")
        self.result_label = ttk.Label(estimate, text=self.t["empty"], font=("Arial", 17, "bold"), wraplength=990)
        self.result_label.pack(anchor="w", pady=(8, 10))
        self.detail_label = ttk.Label(estimate, text=self.t["no_interval"], wraplength=990)
        self.detail_label.pack(anchor="w")
        self.warning_label = ttk.Label(estimate, text="", foreground="#9a4914", wraplength=990)
        self.warning_label.pack(anchor="w", pady=8)
        ttk.Label(explain, text=self.t["global"], wraplength=990).pack(anchor="w")
        self.selected_feature = tk.StringVar(value="MedInc")
        select = ttk.Combobox(explain, textvariable=self.selected_feature, values=list(FEATURES), state="readonly", width=24)
        select.pack(anchor="w", pady=10)
        self.dale_message = ttk.Label(explain, text="", foreground="#9a4914", wraplength=990)
        self.dale_message.pack(anchor="w")
        self.plot_frame = ttk.Frame(explain)
        self.plot_frame.pack(fill="both", expand=True)
        select.bind("<<ComboboxSelected>>", lambda _: self.plot_dale())
        self.plot_dale()
        ttk.Label(experiment, text=self.t["metric_note"], wraplength=980).pack(anchor="w", pady=(0, 14))
        columns = ("Model", "MAE USD", "RMSE USD", "R²")
        tree = ttk.Treeview(experiment, columns=columns, show="headings", height=5)
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=210, anchor="center")
        for name, metrics in self.results["metrics"].items():
            tree.insert("", "end", values=(name, f'{metrics["mae_usd"]:,.0f}', f'{metrics["rmse_usd"]:,.0f}', f'{metrics["r2"]:.4f}'))
        tree.pack(fill="x")
        sizes = " / ".join(str(self.results["split"][part]["n"]) for part in ("train", "validation", "test"))
        architecture = " → ".join(map(str, self.results["model_parameters"]["mlp"]["architecture"]))
        info = (f'California Housing · {self.results["dataset"]["rows"]:,} · 1990 · USD\n'
                f'Train / Validation / Test: {sizes} · seed {self.results["seed"]}\n'
                f'MLP: {architecture} · ReLU · Adam\nDALE: {self.results["dale"]["bins"]} bins · training reference\n\n' + self.t["scope"])
        ttk.Label(experiment, text=info, wraplength=980, font=("Arial", 12), justify="left").pack(anchor="w", pady=22)

    def example_values(self):
        data = self.example.get("features", self.example.get("input", self.example))
        return [data[k] for k in FEATURES] if isinstance(data, dict) else list(data)

    def fill_example(self):
        for field, value in zip(self.fields, self.example_values()):
            field.set(str(value))
        self.last_result = None
        self.result_label.config(text=self.t["empty"])
        self.warning_label.config(text="")
        self.detail_label.config(text=self.t["no_interval"])

    def predict(self):
        try:
            values = validate_values([v.get() for v in self.fields])
            prediction = float(self.predictor.predict(values)[0])
            if not np.isfinite(prediction):
                raise ValueError("Nonfinite prediction")
        except (ValueError, RuntimeError):
            self.last_result = None
            self.result_label.config(text=self.t["empty"])
            self.warning_label.config(text=self.t["error"])
            self.detail_label.config(text=self.t["no_interval"])
            return
        ranges = self.results["dataset"].get("feature_ranges_train", {})
        outside = [f for i, f in enumerate(FEATURES) if f in ranges and not ranges[f]["min"] <= values[0, i] <= ranges[f]["max"]]
        self.last_result = {"features": dict(zip(FEATURES, values[0].tolist())), "prediction_usd": prediction,
                            "dataset": "California Housing 1990 census block groups", "model": "MLP", "out_of_training_range": outside,
                            "scope": "Aggregate historical median value; not a current individual property appraisal", "prediction_interval": None}
        self.result_label.config(text=f'{self.t["predicted"]}: {prediction:,.0f} USD')
        actual = self.example.get("target_usd", self.example.get("observed_target_usd"))
        is_example = np.allclose(values[0], self.example_values(), rtol=0, atol=1e-10)
        details = self.t["no_interval"]
        if actual is not None and is_example:
            details += f'\n{self.t["actual"]}: {actual:,.0f} USD'
        self.detail_label.config(text=details)
        warning = self.t["ood"] + ", ".join(outside) if outside else ""
        if prediction <= 0:
            warning += "\n" + ("Теріс болжам: модель бұл кіріс үшін жарамсыз." if self.language.get() == "kk" else "Неположительный прогноз: модель не подходит для этого входа.")
        self.warning_label.config(text=warning.strip())

    def plot_dale(self):
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
        feature = self.selected_feature.get()
        data = self.dale.get("features", self.dale)[feature]
        edges = np.asarray(data["edges"])
        counts = np.asarray(data["counts"])
        effect = data.get("centered_effect_edges_usd")
        figure = Figure(figsize=(9, 4.7), dpi=100, layout="constrained")
        top, bottom = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        if effect is not None:
            effect = np.asarray(effect)
            grid = edges if len(effect) == len(edges) else (edges[:-1] + edges[1:]) / 2
            top.plot(grid, effect, color="#235b9c", linewidth=2)
            top.axhline(0, color="#777777", linewidth=0.7)
            self.dale_message.config(text="")
        else:
            self.dale_message.config(text=self.t["missing"])
        top.set_ylabel(self.t["effect"])
        top.grid(alpha=0.15)
        bottom.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color="#78a4c8", edgecolor="white")
        bottom.set_ylabel("n")
        bottom.set_xlabel(feature)
        self.canvas = FigureCanvasTkAgg(figure, master=self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def export(self):
        if self.last_result is None:
            return
        # Recompute so edited fields cannot be exported with a stale result.
        self.predict()
        if self.last_result is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")], initialfile="prediction.json")
        if path:
            Path(path).write_text(json.dumps(self.last_result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            messagebox.showinfo(self.t["export"], self.t["saved"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", choices=["kk", "ru"], default="kk")
    parser.add_argument("--smoke", action="store_true", help="Create UI, fill real example, predict, verify, then exit")
    args = parser.parse_args()
    root = tk.Tk()
    app = CourseworkApp(root, args.language)
    if args.smoke:
        app.fill_example()
        app.predict()
        root.update()
        assert app.last_result is not None
        print(json.dumps({"ui": "PASS", "language": args.language, "prediction_usd": app.last_result["prediction_usd"]}))
        root.destroy()
    else:
        root.mainloop()


if __name__ == "__main__":
    main()
