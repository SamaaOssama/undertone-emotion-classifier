"""Undertone — read the emotional undertone of any text.

Gradio app for the GoEmotions 6-class emotion classifier
(LSTM, GRU, BiLSTM + Attention, fine-tuned DistilBERT).

Run:  python app.py
Env:  ARTIFACTS_DIR   folder with config.json, vocab.json, *.pt, distilbert/   (default: artifacts)
      DISTILBERT_PATH local folder or Hugging Face Hub id for the DistilBERT model (optional)
"""
from __future__ import annotations

import html
import inspect
import os
import re
import tempfile

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from emotion_core import EKMAN_MAPPING, EMOTIONS, RESULT_KEYS, EmotionEngine

engine = EmotionEngine(os.getenv("ARTIFACTS_DIR", "artifacts"), os.getenv("DISTILBERT_PATH"))
DEFAULT_MODEL = "DistilBERT" if "DistilBERT" in engine.names else engine.names[0]

# ---------------------------------------------------------------- design tokens
INK, MUTED, LINE, SURFACE, PAGE = "#1A1D33", "#5E6480", "#DCE0EB", "#FFFFFF", "#F4F6FB"
FONT_BODY, FONT_DISPLAY = "Figtree", "Bricolage Grotesque"
PLOT_FONT = f"{FONT_BODY}, system-ui, -apple-system, Segoe UI, sans-serif"
PLOT_DISPLAY = f"{FONT_DISPLAY}, {PLOT_FONT}"
COLORS = {  # one fixed hue per emotion, used everywhere: verdict, ribbon, bars, highlights, arc
    "anger": "#D7263D", "disgust": "#5E8C31", "fear": "#6A4C93",
    "joy": "#E8A200", "sadness": "#2E6FDB", "surprise": "#00A0A0",
}
DESCRIPTIONS = {
    "anger": "Frustration, irritation and disapproval.",
    "disgust": "Revulsion at something gross, vile or offensive.",
    "fear": "Worry, nervousness and dread about what might happen.",
    "joy": "Happiness in the broad sense: gratitude, love, amusement, pride, optimism.",
    "sadness": "Loss, disappointment, regret and embarrassment.",
    "surprise": "The unexpected, plus curiosity, confusion and realization.",
}


def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a:.2f})"


def base_layout(fig, height=320, title=None, **kw):
    fig.update_layout(
        height=height, margin=dict(l=10, r=20, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=PLOT_FONT, color=INK, size=13),
        title=dict(text=title, font=dict(family=PLOT_DISPLAY, size=17), x=0, xanchor="left"),
        hoverlabel=dict(font_family=PLOT_FONT), **kw)
    return fig


def empty_fig(message, height=320):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(color=MUTED, size=14), x=0.5, y=0.5,
                       xref="paper", yref="paper")
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    return base_layout(fig, height)


# ---------------------------------------------------------------- components
def ribbon_html(probs: dict | None = None) -> str:
    """The signature element: one strip, six emotions, width = probability."""
    probs = probs or {e: 1 / 6 for e in EMOTIONS}
    segs = "".join(
        f'<span class="seg" style="flex-grow:{max(p, 0.002):.4f};background:{COLORS[e]}" '
        f'title="{e} {p:.0%}"></span>' for e, p in probs.items())
    return f'<div class="ribbon" role="img" aria-label="Emotion mix">{segs}</div>'


def verdict_html(probs: dict, model_name: str) -> str:
    ranked = sorted(probs.items(), key=lambda x: -x[1])
    (top, p1), (second, p2) = ranked[0], ranked[1]
    c = COLORS[top]
    if p1 < 0.5 and p2 >= 0.25:
        note = (f'<p class="mixed">Mixed signal: this also reads as <b style="color:{COLORS[second]}">{second}</b> '
                f'({p2:.0%}). Short or sarcastic text often lands between two emotions.</p>')
    elif p1 < 0.4:
        note = '<p class="mixed">Low confidence: the text has no strong emotional cue the model recognises.</p>'
    else:
        note = ""
    merged = ", ".join(x for x in EKMAN_MAPPING[top] if x != top)
    merged_line = f'<p class="merged">Includes: {merged}.</p>' if merged else ""
    return f"""
<div class="verdict" style="--c:{c};--tint:{rgba(c, .09)}">
  <p class="v-kicker">Dominant emotion</p>
  <p class="v-emotion">{top}</p>
  <p class="v-conf"><b>{p1:.0%}</b> confidence with {html.escape(model_name)}</p>
  {ribbon_html(probs)}
  <p class="v-desc">{DESCRIPTIONS[top]}</p>
  {merged_line}{note}
</div>"""


def placeholder_verdict() -> str:
    return f"""
<div class="verdict idle">
  <p class="v-kicker">Dominant emotion</p>
  <p class="v-emotion idle-text">Waiting for text</p>
  {ribbon_html()}
  <p class="v-desc">Write or paste a sentence, then press Analyze. The strip shows how the six emotions split.</p>
</div>"""


def bars_fig(probs: dict) -> go.Figure:
    ranked = sorted(probs.items(), key=lambda x: x[1])  # ascending -> largest on top
    top = ranked[-1][0]
    fig = go.Figure(go.Bar(
        x=[p for _, p in ranked], y=[e for e, _ in ranked], orientation="h",
        marker=dict(color=[COLORS[e] if e == top else rgba(COLORS[e], .38) for e, _ in ranked]),
        text=[f"{p:.1%}" for _, p in ranked], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%", showgrid=True, gridcolor=LINE, zeroline=False)
    fig.update_yaxes(showgrid=False)
    return base_layout(fig, 300, title=f"{top.capitalize()} leads at {probs[top]:.0%}", bargap=0.35)


def explanation_html(pred) -> str:
    c = COLORS[pred.top]
    spans = []
    for tok, w in zip(pred.tokens, pred.weights):
        t = html.escape(tok)
        if w >= 0:
            spans.append(f'<span class="tok" style="background:{rgba(c, 0.08 + 0.72 * w)}" '
                         f'title="{w:+.2f}">{t}</span>')
        else:  # occlusion only: word pushes *against* the prediction
            spans.append(f'<span class="tok against" style="background:{rgba("#8A90A8", 0.10 + 0.45 * -w)}" '
                         f'title="{w:+.2f}">{t}</span>')
    if pred.explanation == "attention":
        how = ("Shading is the model's <b>attention weight</b>: how much each word contributed to the "
               "sentence summary the classifier read.")
    else:
        how = (f"Shading shows how much the <b>{pred.top}</b> score drops when the word is removed. "
               "Grey words pull the other way.")
    return f'<div class="explain"><div class="tokens">{" ".join(spans)}</div><p class="how">{how}</p></div>'


# ---------------------------------------------------------------- handlers
def analyze(text, model_name):
    text = (text or "").strip()
    if not text:
        return placeholder_verdict(), empty_fig("The confidence chart appears here."), \
            '<div class="explain"><p class="how">Word-level explanation appears after analysis.</p></div>'
    pred = engine.explain(text, model_name)
    return verdict_html(pred.probs, model_name), bars_fig(pred.probs), explanation_html(pred)


def compare(text):
    text = (text or "").strip()
    if not text:
        return empty_fig("Enter text to compare all models.", 330), ""
    names = engine.names
    P = np.vstack([engine.predict_proba([text], n)[0] for n in names])
    fig = go.Figure(go.Heatmap(
        z=P, x=EMOTIONS, y=names, zmin=0, zmax=1, colorscale=[[0, "#FFFFFF"], [1, "#8D93B5"]],
        text=[[f"{v:.0%}" for v in row] for row in P], texttemplate="%{text}",
        hovertemplate="%{y} → %{x}: %{z:.1%}<extra></extra>", showscale=False, xgap=3, ygap=3))
    fig.update_yaxes(autorange="reversed")
    tops = [EMOTIONS[i] for i in P.argmax(1)]
    votes = pd.Series(tops).value_counts()
    winner = votes.index[0]
    title = (f"All {len(names)} models agree on {winner}" if len(votes) == 1
             else f"{votes.iloc[0]} of {len(names)} models choose {winner}")
    base_layout(fig, 90 + 60 * len(names), title=title)
    rows = "".join(
        f'<tr><td>{html.escape(n)}</td><td><span class="dot" style="background:{COLORS[t]}"></span>{t}</td>'
        f'<td class="num">{P[i].max():.0%}</td></tr>' for i, (n, t) in enumerate(zip(names, tops)))
    table = f'<table class="cmp"><thead><tr><th>Model</th><th>Prediction</th><th>Confidence</th></tr></thead>{rows}</table>'
    return fig, table


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def emotional_arc(text, model_name):
    sents = [s.strip() for s in SENT_SPLIT.split(text or "") if len(s.strip()) > 1]
    if len(sents) < 2:
        return empty_fig("Paste at least two sentences to see how the emotion shifts.", 380), ""
    sents = sents[:80]
    P = engine.predict_proba(sents, model_name)
    x = list(range(1, len(sents) + 1))
    hover = [html.escape(s[:90] + ("…" if len(s) > 90 else "")) for s in sents]
    fig = go.Figure()
    for j, e in enumerate(EMOTIONS):
        fig.add_trace(go.Scatter(
            x=x, y=P[:, j], name=e, mode="lines", stackgroup="one", line=dict(width=0.6, color=COLORS[e]),
            fillcolor=rgba(COLORS[e], .78), customdata=hover,
            hovertemplate=f"<b>{e}</b> %{{y:.0%}}<br>%{{customdata}}<extra></extra>"))
    tops = [EMOTIONS[i] for i in P.argmax(1)]
    shifts = sum(a != b for a, b in zip(tops, tops[1:]))
    fig.update_xaxes(title="Sentence", dtick=1 if len(sents) <= 25 else None, showgrid=False)
    fig.update_yaxes(tickformat=".0%", range=[0, 1], gridcolor=LINE)
    base_layout(fig, 380, title=f"{len(sents)} sentences, {shifts} emotional shift{'s' if shifts != 1 else ''}",
                legend=dict(orientation="h", y=-0.22), hovermode="x unified")
    items = "".join(
        f'<li style="--c:{COLORS[t]}"><span class="n">{i}</span><span class="tag">{t} {P[i - 1].max():.0%}</span>'
        f'<span class="s">{html.escape(s)}</span></li>' for i, (s, t) in enumerate(zip(sents, tops), 1))
    return fig, f'<ol class="arc-list">{items}</ol>'


def batch_classify(file, column, model_name):
    if file is None:
        return empty_fig("Upload a CSV to see the emotion breakdown.", 300), None, None
    path = file if isinstance(file, str) else file.name
    df = pd.read_csv(path)
    column = (column or "").strip() or df.columns[0]
    if column not in df.columns:
        raise gr.Error(f"Column '{column}' not found. Available columns: {', '.join(map(str, df.columns))}")
    df = df.head(5000).copy()
    texts = df[column].fillna("").astype(str).tolist()
    P = engine.predict_proba(texts, model_name)
    df["emotion"] = [EMOTIONS[i] for i in P.argmax(1)]
    P = P.astype(np.float64)
    df["confidence"] = P.max(1).round(4)
    for j, e in enumerate(EMOTIONS):
        df[f"p_{e}"] = P[:, j].round(4)
    counts = df["emotion"].value_counts().reindex(EMOTIONS, fill_value=0).sort_values()
    fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h",
                           marker_color=[COLORS[e] for e in counts.index],
                           text=[f"{v} ({v / len(df):.0%})" for v in counts.values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x}<extra></extra>"))
    fig.update_xaxes(showgrid=True, gridcolor=LINE, range=[0, counts.max() * 1.25],
                     dtick=max(1, int(np.ceil(counts.max() / 5))), tickformat=",d")
    leaders = counts[counts == counts.max()].index.tolist()
    title = (f"{leaders[0].capitalize()} is the most common emotion in {len(df):,} rows" if len(leaders) == 1
             else f"{len(leaders)} emotions tie for most common in {len(df):,} rows")
    base_layout(fig, 300, title=title)
    out = os.path.join(tempfile.mkdtemp(), "emotions_labeled.csv")
    df.to_csv(out, index=False)
    preview = df[[column, "emotion", "confidence"]].head(50)
    return fig, preview, out


def make_sample_csv():
    rows = ["This update is fantastic, thank you!", "Why does the app keep crashing?? So annoying.",
            "I'm nervous about the exam tomorrow.", "Wait, they actually shipped it already?",
            "That smell in the kitchen is revolting.", "I really miss the old design."]
    path = os.path.join(tempfile.mkdtemp(), "sample_comments.csv")
    pd.DataFrame({"text": rows}).to_csv(path, index=False)
    return path


def report_fig():
    rows = [(n, engine.results.get(RESULT_KEYS[n])) for n in engine.names]
    rows = [(n, r) for n, r in rows if r]
    if not rows:
        return empty_fig("No test results found in config.json."), pd.DataFrame()
    rows.sort(key=lambda x: x[1]["macro_f1"])
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[n for n, _ in rows], x=[r["accuracy"] for _, r in rows], name="Accuracy",
                         orientation="h", marker_color=rgba(INK, .25),
                         text=[f"{r['accuracy']:.3f}" for _, r in rows], textposition="outside"))
    fig.add_trace(go.Bar(y=[n for n, _ in rows], x=[r["macro_f1"] for _, r in rows], name="Macro F1",
                         orientation="h", marker_color=INK,
                         text=[f"{r['macro_f1']:.3f}" for _, r in rows], textposition="outside"))
    best = rows[-1][0]
    fig.update_xaxes(range=[0, 1.05], gridcolor=LINE)
    base_layout(fig, 330, title=f"{best} has the best macro F1 on the held-out test set",
                barmode="group", legend=dict(orientation="h", y=-0.15))
    table = pd.DataFrame([{
        "Model": n, "Accuracy": round(r["accuracy"], 4), "Macro F1": round(r["macro_f1"], 4),
        "Weighted F1": round(r["weighted_f1"], 4),
        "Parameters": f"{r['params'] / 1e6:.1f}M" if r.get("params") else "–",
        "Train time (s)": round(r["train_time_s"]) if r.get("train_time_s") else "–",
    } for n, r in reversed(rows)])
    return fig, table


# ---------------------------------------------------------------- theme & css
THEME_VARS = dict(
    body_background_fill=PAGE, body_text_color=INK, body_text_color_subdued=MUTED,
    background_fill_primary=SURFACE, background_fill_secondary=PAGE,
    block_background_fill=SURFACE, block_border_color=LINE, block_border_width="1px",
    block_shadow="none", block_label_text_color=MUTED, block_title_text_color=INK,
    block_label_background_fill=SURFACE, border_color_primary=LINE,
    input_background_fill=SURFACE, input_border_color=LINE, input_border_color_focus=INK,
    input_placeholder_color="#9AA0B8",
    button_primary_background_fill=INK, button_primary_background_fill_hover="#2C3156",
    button_primary_text_color="#FFFFFF", button_secondary_background_fill=SURFACE,
    button_secondary_background_fill_hover="#ECEEF5",
    button_secondary_border_color=LINE, button_secondary_text_color=INK,
    color_accent=INK, color_accent_soft="#E6E8F2", border_color_accent=INK,
    checkbox_label_background_fill=SURFACE, checkbox_label_text_color=INK,
    checkbox_label_background_fill_selected=INK, checkbox_label_text_color_selected="#FFFFFF",
    checkbox_background_color=SURFACE, checkbox_border_color=LINE,
    table_even_background_fill=SURFACE, table_odd_background_fill="#F8F9FC",
)
theme = gr.themes.Base(
    font=[gr.themes.GoogleFont(FONT_BODY), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    radius_size=gr.themes.sizes.radius_md,
)
# The palette is designed for a light page: use the same values when the visitor's OS is in dark mode,
# so nothing turns dark-on-dark.
theme.set(**THEME_VARS, **{f"{k}_dark": v for k, v in THEME_VARS.items() if hasattr(theme, f"{k}_dark")})

# Belt and braces: also ask Gradio for its light mode explicitly.
FORCE_LIGHT_JS = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800'
        '&family=Figtree:wght@400;600;700&display=swap" rel="stylesheet">')

CSS = f"""
.gradio-container {{ max-width: 1180px !important; margin: 0 auto; color-scheme: light; }}
body, .dark {{ background: {PAGE} !important; }}
.masthead {{ padding: 28px 4px 8px; }}
.masthead h1 {{ font-family: '{FONT_DISPLAY}', system-ui, sans-serif; font-weight: 800; font-size: clamp(2.4rem, 5vw, 3.6rem);
  letter-spacing: -0.035em; line-height: 1; margin: 0 0 10px; color: {INK}; }}
.masthead p {{ color: {MUTED}; font-size: 1.08rem; max-width: 62ch; margin: 0 0 18px; line-height: 1.5; }}
.masthead .ribbon {{ height: 10px; }}

.ribbon {{ display: flex; gap: 3px; height: 14px; border-radius: 999px; overflow: hidden; margin: 16px 0 14px; }}
.ribbon .seg {{ display: block; min-width: 2px; transition: flex-grow .7s cubic-bezier(.2,.8,.2,1); }}

.verdict {{ background: var(--tint, #F7F8FC); border-left: 6px solid var(--c, {LINE}); border-radius: 10px;
  padding: 22px 26px 18px; min-height: 280px; }}
.verdict p {{ margin: 0; }}
.v-kicker {{ color: {MUTED}; font-size: .95rem; }}
.v-emotion {{ font-family: '{FONT_DISPLAY}', sans-serif; font-weight: 800; font-size: clamp(3rem, 7vw, 5.2rem);
  line-height: .95; letter-spacing: -0.04em; color: var(--c); text-transform: capitalize; margin: 4px 0 8px !important; }}
.v-emotion.idle-text {{ color: #B4B9CC; font-size: clamp(2rem, 4vw, 3rem); text-transform: none; }}
.v-conf {{ font-size: 1.05rem; }}
.v-desc {{ font-size: 1rem; line-height: 1.5; }}
.merged {{ color: {MUTED}; font-size: .92rem; margin-top: 6px !important; }}
.mixed {{ margin-top: 12px !important; padding-top: 10px; border-top: 1px dashed {LINE}; font-size: .95rem; }}

.explain {{ padding: 6px 4px; }}
.tokens {{ font-size: 1.15rem; line-height: 2.2; }}
.tok {{ padding: 3px 6px; border-radius: 5px; }}
.tok.against {{ color: #4A4F66; }}
.how {{ color: {MUTED}; font-size: .92rem; margin: 8px 0 0; }}

table.cmp {{ width: 100%; border-collapse: collapse; font-size: .98rem; border: none !important; }}
table.cmp tr, table.cmp th, table.cmp td {{ border-left: none !important; border-right: none !important; border-top: none !important; }}
table.cmp th {{ text-align: left; color: {MUTED}; font-weight: 400; border-bottom: 1px solid {LINE}; padding: 8px 6px; }}
table.cmp td {{ padding: 9px 6px; border-bottom: 1px solid {LINE}; }}
table.cmp td.num {{ font-variant-numeric: tabular-nums; }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; vertical-align: 0; }}

.arc-list {{ list-style: none; padding: 0; margin: 0; }}
.arc-list li {{ display: grid; grid-template-columns: 2.2rem 8.5rem 1fr; gap: 10px; align-items: baseline;
  padding: 9px 0; border-bottom: 1px solid {LINE}; }}
.arc-list .n {{ color: {MUTED}; font-variant-numeric: tabular-nums; }}
.arc-list .tag {{ color: var(--c); font-weight: 700; text-transform: capitalize; }}
.arc-list .tag::before {{ content: ""; display: inline-block; width: 9px; height: 9px; border-radius: 50%;
  background: var(--c); margin-right: 7px; }}

.footnote {{ color: {MUTED}; font-size: .9rem; padding: 18px 4px 30px; }}
@media (max-width: 640px) {{
  .arc-list li {{ grid-template-columns: 1.6rem 1fr; }}
  .arc-list .s {{ grid-column: 2; }}
  .verdict {{ padding: 18px; }}
}}
@media (prefers-reduced-motion: reduce) {{ .ribbon .seg {{ transition: none; }} }}
"""

# ---------------------------------------------------------------- layout
EXAMPLES = [
    "I can't believe they cancelled the show after that cliffhanger, this is so frustrating!",
    "Thank you so much for the birthday wishes, you all made my day!",
    "I have a job interview tomorrow and I can't stop shaking.",
    "Wait, you're telling me the whole thing was filmed in one take?",
    "Someone left old tuna in the office microwave. Absolutely vile.",
    "I visited my grandmother's house for the last time today before they sell it.",
]
STORY = ("I finally got the acceptance email this morning! I read it three times to be sure. "
         "Then I realised the tuition is almost double what I expected. "
         "I honestly don't know how I'm going to pay for it. "
         "My dad called an hour later and said the family would figure it out together. "
         "I cried a little, but I feel so lucky right now.")

blocks_kwargs = dict(title="Undertone: emotion classifier")
style_kwargs = dict(theme=theme, css=CSS, head=HEAD, js=FORCE_LIGHT_JS)
launch_accepts_style = "css" in inspect.signature(gr.Blocks.launch).parameters  # Gradio 6 moved these to launch()
if not launch_accepts_style:
    blocks_kwargs.update(style_kwargs)

with gr.Blocks(**blocks_kwargs) as demo:
    gr.HTML(f"""
<header class="masthead">
  <h1>Undertone</h1>
  <p>Paste any sentence and see which of six emotions it carries, how sure each model is,
  and which words gave it away. Trained on 28k Reddit comments from Google's GoEmotions.</p>
  {ribbon_html()}
</header>""")

    with gr.Tabs():
        # ---------------- Analyze
        with gr.Tab("Analyze"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    inp = gr.Textbox(label="Your text", lines=5, max_lines=12, autofocus=True,
                                     placeholder="e.g. I waited two hours and they still lost my order.")
                    model_dd = gr.Radio(engine.names, value=DEFAULT_MODEL, label="Model")
                    with gr.Row():
                        clear_btn = gr.Button("Clear", variant="secondary")
                        run_btn = gr.Button("Analyze", variant="primary")
                    gr.Examples(EXAMPLES, inputs=inp, label="Try an example")
                with gr.Column(scale=6):
                    verdict = gr.HTML(placeholder_verdict())
                    bars = gr.Plot(empty_fig("The confidence chart appears here."), show_label=False)
            gr.Markdown("### Why this emotion?")
            explain_out = gr.HTML('<div class="explain"><p class="how">Word-level explanation appears after analysis.</p></div>')

            for trig in (run_btn.click, inp.submit, model_dd.change):
                trig(analyze, [inp, model_dd], [verdict, bars, explain_out])
            clear_btn.click(lambda: ("",) + analyze("", DEFAULT_MODEL), None, [inp, verdict, bars, explain_out])

        # ---------------- Compare
        with gr.Tab("Compare models"):
            gr.Markdown("Run the same text through every trained model and see where they disagree.")
            with gr.Row(equal_height=False):
                with gr.Column(scale=4):
                    cmp_in = gr.Textbox(label="Text", lines=4,
                                        value="Oh great, another Monday meeting that could have been an email.")
                    cmp_btn = gr.Button("Compare", variant="primary")
                    cmp_table = gr.HTML()
                with gr.Column(scale=7):
                    cmp_plot = gr.Plot(show_label=False)
            cmp_btn.click(compare, cmp_in, [cmp_plot, cmp_table])
            cmp_in.submit(compare, cmp_in, [cmp_plot, cmp_table])

        # ---------------- Emotional arc
        with gr.Tab("Emotional arc"):
            gr.Markdown("Paste a story, review or chat. Each sentence is classified on its own, "
                        "so you can watch the mood change from start to finish.")
            with gr.Row(equal_height=False):
                with gr.Column(scale=4):
                    arc_in = gr.Textbox(label="Paragraph", lines=9, value=STORY)
                    arc_model = gr.Dropdown(engine.names, value=DEFAULT_MODEL, label="Model")
                    arc_btn = gr.Button("Trace the arc", variant="primary")
                with gr.Column(scale=7):
                    arc_plot = gr.Plot(show_label=False)
            arc_list = gr.HTML()
            arc_btn.click(emotional_arc, [arc_in, arc_model], [arc_plot, arc_list])

        # ---------------- Batch
        with gr.Tab("Batch CSV"):
            gr.Markdown("Label a whole file at once: product reviews, survey answers, support tickets. "
                        "Up to 5,000 rows; the result adds `emotion`, `confidence` and one probability column per emotion.")
            with gr.Row(equal_height=False):
                with gr.Column(scale=4):
                    csv_in = gr.File(label="CSV file", file_types=[".csv"])
                    col_in = gr.Textbox(label="Text column", value="text",
                                        info="Leave empty to use the first column.")
                    batch_model = gr.Dropdown(engine.names, value=DEFAULT_MODEL, label="Model")
                    with gr.Row():
                        sample_btn = gr.Button("Load sample file", variant="secondary")
                        batch_btn = gr.Button("Label file", variant="primary")
                    csv_out = gr.File(label="Labeled CSV")
                with gr.Column(scale=7):
                    batch_plot = gr.Plot(show_label=False)
                    batch_table = gr.Dataframe(label="Preview (first 50 rows)", wrap=True, interactive=False)
            sample_btn.click(make_sample_csv, None, csv_in)
            batch_btn.click(batch_classify, [csv_in, col_in, batch_model], [batch_plot, batch_table, csv_out])

        # ---------------- Model report
        with gr.Tab("Model report"):
            fig, tbl = report_fig()
            gr.Plot(fig, show_label=False)
            gr.Dataframe(tbl, interactive=False, label="Test-set results")
            gr.Markdown(f"""
**Data.** GoEmotions (58k Reddit comments, 27 emotions + neutral) mapped to 6 classes with the official Ekman mapping.
Neutral-only and ambiguous comments were removed, leaving ~28k training examples. Joy is ~56% of the data and disgust under 2%,
so **macro F1** (every emotion counts equally) is the headline metric.

**Models.** LSTM and GRU read the sentence left to right and classify from their last state. BiLSTM + Attention reads in both
directions and learns a weight for every word, which is what the *Why this emotion?* panel shows. The three RNNs start
from 300-d GloVe vectors. DistilBERT is a 66M-parameter transformer fine-tuned with the Hugging Face Trainer.

**Explanations.** Attention weights come straight from the BiLSTM. For the other models the app removes one word at a time and
measures how much the top score falls (occlusion), which works for any model but needs one extra pass per word.

**Limits.** Reddit English only; sarcasm, emojis and long documents are weak spots. Every sentence gets one of six emotions,
even neutral ones.
""")

    gr.HTML('<p class="footnote">Built with PyTorch, Hugging Face Transformers and Gradio. '
            'Predictions are statistical guesses, not judgements about the writer.</p>')

if __name__ == "__main__":
    launch_kwargs = style_kwargs if launch_accepts_style else {}
    demo.launch(**launch_kwargs)