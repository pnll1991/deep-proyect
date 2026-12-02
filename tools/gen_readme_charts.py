#!/usr/bin/env python3
"""Generate crisp, publication-grade bilingual (EN/ES) SVG benchmark charts for deep-proyect."""
from __future__ import annotations

import html
from pathlib import Path
import xml.etree.ElementTree as ET

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_deepconf_svg(lang: str) -> str:
    es = lang == "es"
    title = html.escape(
        "Escalado de Inteligencia Test-Time y Ahorro DeepConf (Inkling 2 Mini · RTX 3090)"
        if es else
        "Test-Time Intelligence Scaling & DeepConf Token Savings (Inkling 2 Mini · RTX 3090)"
    )
    subtitle = html.escape(
        "MMLU-Pro pareado exacto (NVFP4 + KV FP8) · Kernel CUDA nativo top-5 logprobs (~25 µs, 0.0 KL)"
        if es else
        "Exact Paired MMLU-Pro (NVFP4 + KV FP8) · Native CUDA top-5 logprobs kernel (~25 µs, 0.0 KL)"
    )

    left_hdr = "1. PROGRESIÓN EN MMLU-PRO (N = 70 PAREADO)" if es else "1. MMLU-PRO ACCURACY PROGRESSION (N = 70 PAIRED)"
    bars_left = [
        ("Greedy (temp=0, 1 pase)" if es else "Greedy (temp=0, 1 pass)", 74.29, "52/70", "#475569", ""),
        ("Sampling oficial (temp=1.0)" if es else "Official Sampling (temp=1.0)", 76.29, "~53.4/70", "#64748b", "+2.0 pts"),
        ("Best-of-3 Voto Mayoría" if es else "Best-of-3 Majority Vote", 78.57, "55/70", "#3b82f6", "+4.3 pts"),
        ("inkling-2-mini-deep (Best-of-3 + Verif.)" if es else "inkling-2-mini-deep (Best-of-3 + Verif.)", 81.43, "57/70", "#8b5cf6", "+7.1 pts"),
        ("deep + Python REPL (proyectado)" if es else "deep + Python REPL (projected)", 84.29, "59/70", "#10b981", "+10.0 pts"),
    ]

    right_hdr = (
        "2. v1 CIEGO vs v3 CUDA + DEEPCONF (SPLITS DIFÍCILES)"
        if es else
        "2. BLIND v1 vs v3 CUDA + DEEPCONF (HARD CONTESTED SPLITS)"
    )
    kpi1_lbl = "ACIERTOS EN SPLITS" if es else "CONTESTED ACCURACY"
    kpi1_sub = "Rescató health:16" if es else "Rescued health:16"
    kpi2_lbl = "TOKENS TOTALES" if es else "TOTAL TOKENS"
    kpi2_sub = "43,175 vs 64,959 tok"
    kpi3_lbl = "VELOCIDAD SPEC + LP" if es else "SPEC + LOGPROBS"
    kpi3_sub = "0% overhead en modo normal" if es else "0% overhead when off"

    leg_v1 = "v1 Best-of-3"
    leg_v3 = "v3 CUDA + DeepConf"

    splits = [
        ("physics:0", 11013, 9558, "-13.2%", "OK"),
        ("philosophy:16", 7987, 7943, "-0.6%", "OK"),
        ("law:16", 12425, 11879, "-4.4%", "OK"),
        ("health:16", 11084, 3712, "-66.5%", "v1 FAIL→OK" if not es else "v1 NO→OK"),
        ("economics:16", 22450, 10083, "-55.1%", "OK"),
    ]

    # Build Left Panel rows
    left_rows_svg = []
    y0 = 154
    for idx, (label, pct, frac, color, gain) in enumerate(bars_left):
        y = y0 + idx * 58
        # Scale 68% .. 88% -> width 80 .. 340
        w = int((pct - 65.0) / 22.0 * 310)
        gain_svg = (
            f'<rect x="{74 + w + 56}" y="{y + 17}" width="62" height="19" rx="9.5" fill="{color}" fill-opacity="0.18"/>'
            f'<text x="{74 + w + 87}" y="{y + 30}" fill="{color}" font-size="11" font-weight="700" text-anchor="middle">{gain}</text>'
            if gain else ""
        )
        left_rows_svg.append(f"""
        <text x="52" y="{y + 11}" fill="#e2e8f0" font-size="12.5" font-weight="600">{label}</text>
        <text x="456" y="{y + 11}" fill="#94a3b8" font-size="11.5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" text-anchor="end">{frac}</text>
        <rect x="52" y="{y + 18}" width="404" height="18" rx="5" fill="#1e293b"/>
        <rect x="52" y="{y + 18}" width="{w}" height="18" rx="5" fill="{color}"/>
        <text x="{52 + w + 8}" y="{y + 31}" fill="#f8fafc" font-size="12.5" font-weight="700">{pct:.1f}%</text>
        {gain_svg}
        """)

    note_left = html.escape(
        "83% unánimes 3/3 (0 costo Verif.) · KV FP8 = KV FP16 (0.0 pts pérdida)"
        if es else
        "83% unanimous 3/3 (0 Verifier cost) · KV FP8 == KV FP16 (0.0 pts loss)"
    )

    # Build Right Panel rows
    right_rows_svg = []
    ry0 = 232
    max_tok = 22450.0
    for idx, (qname, t1, t3, delta, badge) in enumerate(splits):
        y = ry0 + idx * 41
        w1 = max(6, int(t1 / max_tok * 235))
        w3 = max(6, int(t3 / max_tok * 235))
        is_rescue = "FAIL" in badge or "NO" in badge
        b_col = "#10b981" if not is_rescue else "#34d399"
        b_w = 74 if is_rescue else 34
        right_rows_svg.append(f"""
        <text x="522" y="{y + 15}" fill="#cbd5e1" font-size="12" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">{qname}</text>
        <rect x="632" y="{y + 2}" width="238" height="9" rx="3" fill="#1e293b"/>
        <rect x="632" y="{y + 2}" width="{w1}" height="9" rx="3" fill="#64748b" fill-opacity="0.75"/>
        <rect x="632" y="{y + 14}" width="238" height="9" rx="3" fill="#1e293b"/>
        <rect x="632" y="{y + 14}" width="{w3}" height="9" rx="3" fill="#06b6d4"/>
        <text x="924" y="{y + 16}" fill="#34d399" font-size="11.5" font-weight="700" text-anchor="end">{delta}</text>
        <rect x="930" y="{y + 4}" width="{b_w}" height="17" rx="8.5" fill="#10b981" fill-opacity="0.16"/>
        <text x="{930 + b_w / 2}" y="{y + 16}" fill="{b_col}" font-size="10" font-weight="700" text-anchor="middle">{badge}</text>
        """)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 480" width="1040" height="480" role="img" aria-label="{title}">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1120"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>
  <style>
    text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif; }}
  </style>

  <!-- Outer frame -->
  <rect x="0" y="0" width="1040" height="480" rx="16" fill="url(#bgGrad)" stroke="#1e293b" stroke-width="1.5"/>

  <!-- Header -->
  <text x="32" y="40" fill="#f8fafc" font-size="19" font-weight="800">{title}</text>
  <text x="32" y="62" fill="#94a3b8" font-size="12.5">{subtitle}</text>

  <!-- Left Card -->
  <rect x="28" y="82" width="454" height="372" rx="12" fill="#111827" stroke="#1f2937" stroke-width="1.2"/>
  <text x="52" y="112" fill="#94a3b8" font-size="11.5" font-weight="700" letter-spacing="0.06em">{left_hdr}</text>
  <line x1="52" y1="124" x2="456" y2="124" stroke="#1f2937" stroke-width="1"/>
  {"".join(left_rows_svg)}
  <text x="52" y="438" fill="#64748b" font-size="10.8">{note_left}</text>

  <!-- Right Card -->
  <rect x="500" y="82" width="512" height="372" rx="12" fill="#111827" stroke="#1f2937" stroke-width="1.2"/>
  <text x="522" y="112" fill="#94a3b8" font-size="11.5" font-weight="700" letter-spacing="0.06em">{right_hdr}</text>
  <line x1="522" y1="124" x2="990" y2="124" stroke="#1f2937" stroke-width="1"/>

  <!-- 3 KPI mini-cards -->
  <rect x="522" y="136" width="148" height="64" rx="8" fill="#0b1324" stroke="#1e293b"/>
  <text x="534" y="153" fill="#94a3b8" font-size="9.5" font-weight="700" letter-spacing="0.05em">{kpi1_lbl}</text>
  <text x="534" y="176" fill="#10b981" font-size="20" font-weight="800">5/5 <tspan fill="#64748b" font-size="12" font-weight="600">vs 4/5</tspan></text>
  <text x="534" y="192" fill="#64748b" font-size="10">{kpi1_sub}</text>

  <rect x="682" y="136" width="148" height="64" rx="8" fill="#0b1324" stroke="#1e293b"/>
  <text x="694" y="153" fill="#94a3b8" font-size="9.5" font-weight="700" letter-spacing="0.05em">{kpi2_lbl}</text>
  <text x="694" y="176" fill="#06b6d4" font-size="20" font-weight="800">-33.5%</text>
  <text x="694" y="192" fill="#64748b" font-size="10">{kpi2_sub}</text>

  <rect x="842" y="136" width="150" height="64" rx="8" fill="#0b1324" stroke="#1e293b"/>
  <text x="854" y="153" fill="#94a3b8" font-size="9.5" font-weight="700" letter-spacing="0.05em">{kpi3_lbl}</text>
  <text x="854" y="176" fill="#f8fafc" font-size="20" font-weight="800">159 <tspan fill="#94a3b8" font-size="12" font-weight="600">tok/s</tspan></text>
  <text x="854" y="192" fill="#64748b" font-size="10">{kpi3_sub}</text>

  <!-- Legend -->
  <rect x="632" y="212" width="10" height="8" rx="2" fill="#64748b" fill-opacity="0.75"/>
  <text x="647" y="220" fill="#94a3b8" font-size="11">{leg_v1}</text>
  <rect x="742" y="212" width="10" height="8" rx="2" fill="#06b6d4"/>
  <text x="757" y="220" fill="#e2e8f0" font-size="11" font-weight="600">{leg_v3}</text>

  {"".join(right_rows_svg)}
</svg>
"""


def make_cuda_svg(lang: str) -> str:
    es = lang == "es"
    title = (
        "Motor CUDA maya-ik2 en 1× RTX 3090 (24 GB): Línea Base vs deep-proyect"
        if es else
        "CUDA Engine maya-ik2 on 1× RTX 3090 (24 GB): Baseline vs deep-proyect"
    )
    subtitle = (
        "82/82 kernels calientes con 0 spills · Paridad numérica exacta KL = 0.0 (128 / 16K / 65K) · 512/512 greedy idéntico"
        if es else
        "82/82 hot kernels with 0 register spills · Exact numerical parity KL = 0.0 (128 / 16K / 65K) · 512/512 greedy bit-exact"
    )

    cards = [
        {
            "hdr": "FLASH ATTENTION FP8 (131K)",
            "gain": "+57.0%",
            "gain_col": "#10b981",
            "b_lbl": "Base (R0)" if es else "Baseline (R0)",
            "b_val": "44.4 TFLOPS",
            "b_w": 135,
            "a_lbl": "deep-proyect",
            "a_val": "69.7 TFLOPS",
            "a_w": 212,
            "bar_col": "#3b82f6",
            "foot": "18.53 ms → 11.81 ms · 2 CTAs/SM · e4m3x4_h4_s8",
        },
        {
            "hdr": "DECODE EN CONTEXTO LARGO (55K)" if es else "LONG-CONTEXT DECODE (55K)",
            "gain": "+78.8%",
            "gain_col": "#10b981",
            "b_lbl": "Base (R0)" if es else "Baseline (R0)",
            "b_val": "140.8 tok/s",
            "b_w": 119,
            "a_lbl": "deep-proyect",
            "a_val": "251.7 tok/s",
            "a_w": 212,
            "bar_col": "#8b5cf6",
            "foot": (
                "Pico 284.2 tok/s (JSON) · 92.0 tok/s @ 130K (+18.9%)"
                if es else
                "Peak 284.2 tok/s (JSON) · 92.0 tok/s @ 130K (+18.9%)"
            ),
        },
        {
            "hdr": "CONSUMO EN REPOSO CARGADO (P8)" if es else "LOADED IDLE GPU POWER (P8)",
            "gain": "-82.7% W",
            "gain_col": "#10b981",
            "b_lbl": "Base (P2 stuck)" if es else "Baseline (P2)",
            "b_val": "165.6 W",
            "b_w": 212,
            "a_lbl": "deep-proyect (P8)",
            "a_val": "28.7 W",
            "a_w": 37,
            "bar_col": "#10b981",
            "foot": (
                "Downclock real a 210/405 MHz · Arranque en frío 2.50 s (-45%)"
                if es else
                "True P8 downclock (210/405 MHz) · Cold start 2.50 s (-45%)"
            ),
        },
        {
            "hdr": "VRAM LIBRE (MODELO + DRAFTER)" if es else "FREE VRAM (MODEL + DRAFTER)",
            "gain": "+1,183 MiB",
            "gain_col": "#06b6d4",
            "b_lbl": "Base (R0)" if es else "Baseline (R0)",
            "b_val": "1,069 MiB",
            "b_w": 101,
            "a_lbl": "deep-proyect",
            "a_val": "2,252 MiB",
            "a_w": 212,
            "bar_col": "#06b6d4",
            "foot": (
                "128 expertos NVFP4 + DSpark INT8 residentes en 24 GB"
                if es else
                "All 128 NVFP4 experts + INT8 DSpark drafter resident in 24 GB"
            ),
        },
    ]

    card_svgs = []
    positions = [(28, 84), (530, 84), (28, 236), (530, 236)]
    for c, (cx, cy) in zip(cards, positions):
        card_svgs.append(f"""
        <rect x="{cx}" y="{cy}" width="482" height="136" rx="12" fill="#111827" stroke="#1f2937" stroke-width="1.2"/>
        <text x="{cx + 22}" y="{cy + 28}" fill="#94a3b8" font-size="11.5" font-weight="700" letter-spacing="0.06em">{c['hdr']}</text>
        <rect x="{cx + 368}" y="{cy + 12}" width="92" height="22" rx="11" fill="{c['gain_col']}" fill-opacity="0.16"/>
        <text x="{cx + 414}" y="{cy + 27}" fill="{c['gain_col']}" font-size="12" font-weight="800" text-anchor="middle">{c['gain']}</text>

        <text x="{cx + 22}" y="{cy + 58}" fill="#94a3b8" font-size="12">{c['b_lbl']}</text>
        <rect x="{cx + 150}" y="{cy + 46}" width="220" height="15" rx="4" fill="#1e293b"/>
        <rect x="{cx + 150}" y="{cy + 46}" width="{c['b_w']}" height="15" rx="4" fill="#64748b" fill-opacity="0.65"/>
        <text x="{cx + 460}" y="{cy + 58}" fill="#94a3b8" font-size="12" font-weight="600" text-anchor="end">{c['b_val']}</text>

        <text x="{cx + 22}" y="{cy + 85}" fill="#f8fafc" font-size="12" font-weight="700">{c['a_lbl']}</text>
        <rect x="{cx + 150}" y="{cy + 73}" width="220" height="15" rx="4" fill="#1e293b"/>
        <rect x="{cx + 150}" y="{cy + 73}" width="{c['a_w']}" height="15" rx="4" fill="{c['bar_col']}"/>
        <text x="{cx + 460}" y="{cy + 85}" fill="#f8fafc" font-size="12.5" font-weight="800" text-anchor="end">{c['a_val']}</text>

        <text x="{cx + 22}" y="{cy + 116}" fill="#64748b" font-size="11">{c['foot']}</text>
        """)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 396" width="1040" height="396" role="img" aria-label="{title}">
  <defs>
    <linearGradient id="bgGrad2" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1120"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>
  <style>
    text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif; }}
  </style>

  <rect x="0" y="0" width="1040" height="396" rx="16" fill="url(#bgGrad2)" stroke="#1e293b" stroke-width="1.5"/>
  <text x="32" y="38" fill="#f8fafc" font-size="19" font-weight="800">{title}</text>
  <text x="32" y="60" fill="#94a3b8" font-size="12.5">{subtitle}</text>

  {"".join(card_svgs)}
</svg>
"""


def main() -> None:
    for lang in ("en", "es"):
        s1 = make_deepconf_svg(lang)
        s2 = make_cuda_svg(lang)
        ET.fromstring(s1)
        ET.fromstring(s2)
        (OUT_DIR / f"hero-deepconf-{lang}.svg").write_text(s1, encoding="utf-8")
        (OUT_DIR / f"hero-cuda-{lang}.svg").write_text(s2, encoding="utf-8")
    print("Generated and XML-validated 4 SVGs in", OUT_DIR)


if __name__ == "__main__":
    main()
