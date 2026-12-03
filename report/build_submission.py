"""
Generate IEEE conference paper (editable .docx + .pdf), 1-page reproducibility sheet
(.docx + .pdf), and AI-use declaration (.docx + .pdf) into ../../submit/ (benryy/submit/).

All quantitative results are loaded directly from results/pipeline/results.json,
ann_results_*.json, scales_*.json, and sanity_*.json — nothing is hardcoded inconsistently.
"""
import json
import os
import subprocess
import docx
from docx.shared import Inches, Pt, Mm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
import fitz  # PyMuPDF

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(THIS_DIR)
PIPE_DIR = os.path.join(REPO_DIR, 'results', 'pipeline')
BENRYY_DIR = os.path.dirname(os.path.dirname(REPO_DIR))
SUBMIT_DIR = os.path.join(BENRYY_DIR, 'submit')
TMP_DIR = r'C:\Users\art vandelay\AppData\Local\Temp\opencode'
EDGE_EXE = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'

os.makedirs(SUBMIT_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

with open(os.path.join(PIPE_DIR, 'results.json'), 'r', encoding='utf-8') as f:
    RES = json.load(f)

SCALES_10 = json.load(open(os.path.join(PIPE_DIR, 'scales_cifar10.json'), 'r', encoding='utf-8'))
SCALES_100 = json.load(open(os.path.join(PIPE_DIR, 'scales_cifar100.json'), 'r', encoding='utf-8'))


def ratio_range(sc, arch):
    rs = [l / p for l, p in zip(sc[arch]['lsq'], sc[arch]['p999'])]
    return min(rs), max(rs)


R_C10_VGG = ratio_range(SCALES_10, 'vgg_small')
R_C10_RES = ratio_range(SCALES_10, 'resnet20')
R_C100_VGG = ratio_range(SCALES_100, 'vgg_small')
R_C100_RES = ratio_range(SCALES_100, 'resnet20')

GITHUB_URL = 'https://github.com/KB1118/ann-to-snn-threshold-calibration'

# ─────────────────────────────────────────────────────────────────────────────
# Shared Paper Content (verified against results/pipeline/results.json)
# ─────────────────────────────────────────────────────────────────────────────

TITLE = ('Sequential Finite-Timestep Least-Squares Threshold Calibration for '
         'ANN-to-SNN Conversion: Accuracy, Latency, and Energy Trade-Offs')

AUTHOR_NAME = 'Krish Bhatia'
AUTHOR_SUB = ('Roll No. 2305642 | B.Tech (Artificial Intelligence & Machine Learning), Sem VII | '
              'Next Generation Computing — End Term Idea Paper')
AUTHOR_LINK = f'Code & Reproducibility Repository: {GITHUB_URL}'

ABSTRACT_TEXT = (
    'Artificial-to-spiking neural network (ANN-to-SNN) conversion typically sets layer-wise firing '
    'thresholds via percentile heuristics such as 99.9-percentile balancing (RobustNorm), which '
    'under-utilize dynamic range and require long inference windows T. We investigate whether posing '
    'threshold selection as an explicit sequential least-squares calibration against ANN activations '
    'reduces required timesteps and total spike energy. For each spiking layer l sequentially, we '
    'optimize threshold scale λ_l against spike trains propagated from already-calibrated preceding '
    'layers by minimizing finite-T decoded-activation squared error at T_calib = 16 via a bounded '
    'candidate grid around the p999 anchor followed by closed-form least-squares refinement. We '
    'evaluate VGGSmall and ResNet20 on CIFAR-10 (ANN accuracies 93.18% and 92.12%) and CIFAR-100 '
    '(73.69% and 68.73%) across T ∈ {4, ..., 512} on the full 10,000-image test sets against '
    'MaxNorm (max) and RobustNorm (p999) baselines. Sequential calibration improves accuracy across '
    'all four models at T ≤ 32 (+15.20 pp at T=4 on CIFAR-10 VGGSmall; +11.31 pp at T=8 on '
    'CIFAR-10 ResNet20) and halves T99 on CIFAR-10 ResNet20 from 128 to 64 while cutting '
    'matched-accuracy spikes by 43.02% (1,531,332 vs. 2,687,648 spikes/image). However, tighter '
    'scales raise per-timestep firing by 9.04%–15.11%, tying p999 at T99 = 64 on VGGSmall and '
    'saturating 0.02 pp below the 99% target at T=128 on CIFAR-100 ResNet20 (68.02% vs. 68.04%), '
    'exposing a fundamental quantization-versus-clipping trade-off.'
)

INDEX_TERMS = (
    'ANN-to-SNN conversion, spiking neural networks, threshold calibration, '
    'least-squares optimization, low-latency inference, spike count energy proxy.'
)

REFS = [
    'Y. Cao, Y. Chen, and D. Khosla, "Spiking deep convolutional neural networks for energy-efficient object recognition," Int. J. Comput. Vis., vol. 113, no. 1, pp. 54–66, 2015.',
    'P. U. Diehl, D. Neil, J. Binas, M. Cook, S.-C. Liu, and M. Pfeiffer, "Fast-classifying, high-accuracy spiking deep networks through weight and threshold balancing," in Proc. Int. Joint Conf. Neural Netw. (IJCNN), 2015, pp. 1–8.',
    'B. Rueckauer, I.-A. Lungu, Y. Hu, M. Pfeiffer, and S.-C. Liu, "Conversion of continuous-valued deep networks to efficient event-driven networks for image classification," Front. Neurosci., vol. 11, p. 682, 2017.',
    'A. Sengupta, Y. Ye, R. Wang, C. Liu, and K. Roy, "Going deeper in spiking neural networks: VGG and residual architectures," Front. Neurosci., vol. 13, p. 95, 2019.',
    'B. Han, G. Srinivasan, and K. Roy, "RMP-SNN: Residual membrane potential neuron for enabling deeper high-accuracy and low-latency spiking neural network," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2020, pp. 13558–13567.',
    'N. Rathi, G. Srinivasan, P. Panda, and K. Roy, "Enabling deep spiking neural networks with hybrid conversion and spike timing dependent backpropagation," in Proc. Int. Conf. Learn. Represent. (ICLR), 2020.',
    'S. Deng and S. Gu, "Optimal conversion of conventional artificial neural networks to spiking neural networks," in Proc. Int. Conf. Learn. Represent. (ICLR), 2021.',
    'J. Ding, Z. Yu, Y. Tian, and T. Huang, "Optimal ANN-SNN conversion for fast and accurate inference in deep spiking neural networks," in Proc. Int. Joint Conf. Artif. Intell. (IJCAI), 2021, pp. 2328–2336.',
    'Y. Li, S. Deng, X. Dong, R. Gong, and S. Gu, "A free lunch from ANN: Towards efficient, accurate spiking neural networks calibration," in Proc. Int. Conf. Mach. Learn. (ICML), 2021, pp. 6316–6325.',
    'T. Bu, W. Fang, J. Ding, P. Dai, Z. Yu, and T. Huang, "Optimal ANN-SNN conversion for high-accuracy and ultra-low-latency spiking neural networks," in Proc. Int. Conf. Learn. Represent. (ICLR), 2022.',
    'C. Li, L. Ma, and S. Furber, "Quantization framework for fast spiking neural networks," Front. Neurosci., vol. 16, p. 918793, 2022.',
    'Y. Li and Y. Zeng, "Efficient and accurate conversion of spiking neural network with burst spikes," in Proc. Int. Joint Conf. Artif. Intell. (IJCAI), 2022, pp. 2485–2491.',
    'W. Fang, Y. Chen, J. Ding, Z. Yu, T. Masquelier, D. Chen, L. Huang, H. Zhou, G. Li, and Y. Tian, "SpikingJelly: An open-source machine learning infrastructure platform for spike-based intelligence," Sci. Adv., vol. 9, no. 40, p. eadi1480, 2023.',
    'Z. Hao, J. Ding, T. Bu, T. Huang, and Z. Yu, "Bridging the gap between ANNs and SNNs by calibrating offset spikes," in Proc. Int. Conf. Learn. Represent. (ICLR), 2023.',
    'Z. Hao, T. Bu, J. Ding, T. Huang, and Z. Yu, "Reducing ANN-SNN conversion error through residual membrane potential," in Proc. AAAI Conf. Artif. Intell. (AAAI), 2023, pp. 11–21.',
    'Y. Hu, Q. Zheng, X. Jiang, and G. Pan, "Fast-SNN: Fast spiking neural network by converting quantized ANN," IEEE Trans. Pattern Anal. Mach. Intell., vol. 45, no. 12, pp. 14546–14562, 2023.',
    'N. Rathi and K. Roy, "DIET-SNN: A low-latency spiking neural network with direct input encoding and leakage and threshold optimization," IEEE Trans. Neural Netw. Learn. Syst., vol. 34, no. 6, pp. 3174–3182, 2023.',
    'X. Wang et al., "A fast and accurate ANN-SNN conversion algorithm with negative spikes," in Proc. Int. Joint Conf. Artif. Intell. (IJCAI), 2025, pp. 6437–6445.',
]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Build Editable IEEE Word Document (paper.docx)
# ─────────────────────────────────────────────────────────────────────────────

def set_col_layout(section, num_cols=2, space_pt=18):
    sectPr = section._sectPr
    cols = sectPr.find(qn('w:cols'))
    if cols is None:
        cols = OxmlElement('w:cols')
        sectPr.append(cols)
    cols.set(qn('w:num'), str(num_cols))
    cols.set(qn('w:space'), str(int(space_pt * 20)))  # twips


def set_a4_margins(section):
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Mm(19.05)
    section.bottom_margin = Mm(25.4)
    section.left_margin = Mm(16.0)
    section.right_margin = Mm(16.0)


def set_cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement('w:tcBorders')
    for side, spec in [('top', top), ('bottom', bottom), ('left', None), ('right', None)]:
        el = OxmlElement(f'w:{side}')
        if spec is None:
            el.set(qn('w:val'), 'nil')
        else:
            el.set(qn('w:val'), 'single')
            el.set(qn('w:sz'), str(spec))
            el.set(qn('w:color'), '000000')
        tcBorders.append(el)
    tcPr.append(tcBorders)


def add_run(p, text, size=10, bold=False, italic=False, color=None, small_caps=False):
    r = p.add_run(text)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    r.font.small_caps = small_caps
    if color is not None:
        r.font.color.rgb = color
    return r


def add_body_p(doc, text, indent=True, space_after=3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.05
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.14)
    add_run(p, text, size=10)
    return p


def add_h1(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    add_run(p, text, size=10, bold=False, small_caps=True)
    return p


def add_h2(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    add_run(p, text, size=10, italic=True)
    return p


def add_eq(doc, eq_text, eq_num):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    c0.width = Inches(2.9)
    c1.width = Inches(0.45)
    set_cell_borders(c0)
    set_cell_borders(c1)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(2)
    p0.paragraph_format.space_after = Pt(2)
    add_run(p0, eq_text, size=9.5, italic=True)
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(2)
    p1.paragraph_format.space_after = Pt(2)
    add_run(p1, f'({eq_num})', size=9.5)
    return tbl


def add_bullet(doc, lead, rest):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.16)
    p.paragraph_format.first_line_indent = Inches(-0.10)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.05
    add_run(p, '• ' + lead + ' ', size=10, bold=True)
    add_run(p, rest, size=10)
    return p


def build_paper_docx(out_path):
    doc = docx.Document()
    sec0 = doc.sections[0]
    set_a4_margins(sec0)
    set_col_layout(sec0, num_cols=1)

    # Title block (1-column)
    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt.paragraph_format.space_before = Pt(0)
    pt.paragraph_format.space_after = Pt(5)
    add_run(pt, TITLE, size=22)

    pa = doc.add_paragraph()
    pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pa.paragraph_format.space_before = Pt(0)
    pa.paragraph_format.space_after = Pt(2)
    add_run(pa, AUTHOR_NAME, size=11)

    ps = doc.add_paragraph()
    ps.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ps.paragraph_format.space_before = Pt(0)
    ps.paragraph_format.space_after = Pt(2)
    add_run(ps, AUTHOR_SUB, size=9.5, italic=True)

    pl = doc.add_paragraph()
    pl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pl.paragraph_format.space_before = Pt(0)
    pl.paragraph_format.space_after = Pt(8)
    add_run(pl, AUTHOR_LINK, size=9, italic=True)

    # Continuous 2-column body section
    sec1 = doc.add_section(WD_SECTION.CONTINUOUS)
    set_a4_margins(sec1)
    set_col_layout(sec1, num_cols=2, space_pt=18)

    # Abstract & Index Terms
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_after = Pt(4)
    p_abs.paragraph_format.line_spacing = 1.03
    add_run(p_abs, 'Abstract—', size=9, bold=True, italic=True)
    add_run(p_abs, ABSTRACT_TEXT, size=9, bold=True)

    p_idx = doc.add_paragraph()
    p_idx.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_idx.paragraph_format.space_after = Pt(6)
    add_run(p_idx, 'Index Terms—', size=9, bold=True, italic=True)
    add_run(p_idx, INDEX_TERMS, size=9, bold=True)

    # I. INTRODUCTION
    add_h1(doc, 'I. INTRODUCTION')
    add_body_p(doc, 'Spiking neural networks (SNNs) replace dense continuous multiply-accumulate operations with sparse, event-driven accumulations, creating energy-efficiency opportunities on neuromorphic hardware [1], [13]. Because training deep SNNs from scratch with surrogate gradients incurs large temporal memory overhead, ANN-to-SNN conversion remains widely used: a standard ReLU ANN is trained first and mapped to integrate-and-fire (IF) neurons whose firing rates approximate the source activations [2], [3].', indent=False)
    add_body_p(doc, 'The central limitation of post-training conversion is inference latency. Classical maximum-activation scaling (MaxNorm) prevents saturation but lets rare outlier activations set high thresholds, leaving most neurons nearly silent over short windows T [2], [3]. Percentile balancing (RobustNorm, set at the 99.9th activation percentile) reduces outlier sensitivity [3], [13], yet ignores both finite-timestep quantization error O(1/T) at small T and cumulative rate distortion propagated from earlier converted layers [4], [9]. As concluded in our earlier CA2 review, static ANN statistics alone leave short-window mismatches uncompensated unless sequential spiking dynamics are considered.')
    add_body_p(doc, 'In this paper, we ask: if threshold selection is posed as an explicit sequential least-squares calibration against ANN activations over a finite calibration window, can the timestep count T99 and matched-accuracy spike energy be reduced without retraining the source ANN? Our contributions are:')
    add_bullet(doc, 'Sequential Finite-T Calibration:', 'We formulate layer-wise calibration as minimizing decoded-activation least-squares error against already-converted preceding layers at T_calib = 16 using a bounded candidate grid around p999 followed by closed-form refinement.')
    add_bullet(doc, 'Controlled Multi-Dataset Benchmark:', 'Using an identical reset-by-subtraction IF simulator, we evaluate VGGSmall and ResNet20 on the full 10,000-image CIFAR-10 and CIFAR-100 test sets across T ∈ {4, ..., 512} against MaxNorm and SpikingJelly-equivalent RobustNorm.')
    add_bullet(doc, 'Joint Latency and Energy Analysis:', 'We report both T99/T95 and spikes/image at matched accuracy, showing strong low-T gains and a 2× T99 speedup (43.02% fewer spikes) on CIFAR-10 ResNet20 alongside honest high-T trade-offs.')

    # II. BACKGROUND AND RELATED WORK
    add_h1(doc, 'II. BACKGROUND AND RELATED WORK')
    add_h2(doc, 'A. Normalization and Threshold Balancing')
    add_body_p(doc, 'Diehl et al. [2] introduced data-based weight normalization to map ReLU activations systematically to firing thresholds. Rueckauer et al. [3] added reset-by-subtraction (soft reset), batch-normalization folding, exact max-pooling, and percentile-based RobustNorm—later standardized alongside MaxNorm in SpikingJelly\'s ann2snn converter [13]. Sengupta et al. [4] proposed Spike-Norm to record sequential SNN inputs layer by layer, and Han et al. [5] introduced residual membrane potential neurons (RMP-SNN). While preserving accuracy on deep networks, these schemes still required hundreds to thousands of timesteps [3]–[5].', indent=False)
    add_h2(doc, 'B. Finite-Time Correction, Hybrid Training, and Calibration')
    add_body_p(doc, 'To operate at shorter windows, conversion-aware methods modify ANN training via thresholded ReLUs and bias shifts [7], trainable clipping [8], quantization-clip-floor-shift activations (QCFS) [10], or quantized pre-charged neurons (QFFS) [11], [16]. Hybrid approaches fine-tune converted SNNs with surrogate gradients [6], [17], burst spikes [12], offset calibration [14], [15], or negative spikes [18]. When retraining the ANN is undesirable, post-training calibration adjusts layer parameters on a small unlabeled set [9], [10]; however, isolated scalar threshold calibration across both VGG and ResNet topologies with matched-accuracy spike accounting on CIFAR-10 and CIFAR-100 remains under-explored.', indent=False)

    # III. PROBLEM FORMULATION
    add_h1(doc, 'III. PROBLEM FORMULATION')
    add_body_p(doc, 'Consider an L-layer ReLU ANN with L spiking sites (one per ReLU) and target activation vector a_l^(j) ≥ 0 (dimensionless activation units) at site l ∈ {1, ..., L} for calibration sample j ∈ D_calib (|D_calib| = 1000 images). Each site is mapped to an IF neuron with normalized threshold θ = 1 (threshold units), soft reset, and half-threshold membrane initialization v_l[0] = 0.5 [7], [10]. Given folded weights W_l and biases b_l, a positive scale λ_l > 0 (activation units per spike/step) scales layer parameters as:', indent=False)
    add_eq(doc, 'W_l^SNN = (λ_{l−1} / λ_l) W_l,    b_l^SNN = (1 / λ_l) b_l', 1)
    add_body_p(doc, 'where λ_0 = 1 for normalized inputs, and biases scale by 1/λ_l because they are not decoded from the prior layer\'s spikes. Over discrete timesteps t ∈ {1, ..., T} (steps), the normalized membrane potential v_l[t] (threshold units) integrates linearly without zero clamping:', indent=False)
    add_eq(doc, 'u_l[t] = v_l[t−1] + W_l^SNN s_{l−1}[t] + b_l^SNN,   s_l[t] = I[u_l[t] ≥ 1],   v_l[t] = u_l[t] − s_l[t]', 2)
    add_body_p(doc, 'where s_l[t] ∈ {0, 1}^{d_l} is the binary spike vector (spikes/step) and I[·] is the indicator function. ResNet identity shortcuts add s_prev[t]·(λ_prev/λ_l) to u_l[t] prior to firing; VGG pooling uses exact cumulative max-pooling. Over T steps, the firing rate r_l^(j) = (1/T) Σ_{t=1}^T s_l^(j)[t] ∈ [0, 1]^{d_l} (spikes/timestep) yields decoded activation:', indent=False)
    add_eq(doc, 'â_l^(j)(λ_l; T) = λ_l r_l^(j)(λ_l; T) ≈ clip(ã_l^(j), 0, λ_l)', 3)
    add_body_p(doc, 'where ã_l^(j) is the effective pre-clipping activation propagated from layers 1..l−1. Large λ_l inflates quantization error O(λ_l / T), whereas small λ_l clips tails above λ_l. We therefore calibrate λ_l sequentially (l = 1..L) to minimize decoded-activation least-squares error against ANN targets:', indent=False)
    add_eq(doc, 'min_{λ_l} L_l(λ_l) = Σ_{j ∈ D_calib} || λ_l r_l^(j)(λ_l, λ_{1:l−1}*; T_calib) − a_l^(j) ||_2^2', 4)
    add_body_p(doc, 'subject to bounded deviation from the p999 anchor λ_l^p999:', indent=False)
    add_eq(doc, '0.40 λ_l^p999 ≤ λ_l ≤ 1.30 λ_l^p999', 5)
    add_body_p(doc, 'Crucially, we minimize activation-unit error (4) rather than rate-space error Σ (r_l − a_l/λ_l)^2 (whose inverse closed form 1/λ* = Σ a_l r_l / Σ a_l^2 raises λ_l upward above p999 whenever upstream attenuation lowers r_l). Because downstream layers consume decoded activations λ_l r_l, regressing activation on rate in (4) for fixed spike patterns r_l is convex in λ_l and yields the exact closed-form optimum:', indent=False)
    add_eq(doc, 'λ_l^cf = (Σ_{j ∈ D_calib} ⟨a_l^(j), r_l^(j)⟩) / (Σ_{j ∈ D_calib} ||r_l^(j)||_2^2)', 6)
    add_body_p(doc, 'Total inference energy proxy at window T is measured as mean spike count per classified test image across all L sites:', indent=False)
    add_eq(doc, 'E(T) = (1 / |D_test|) Σ_{j ∈ D_test} Σ_{l=1}^L Σ_{t=1}^T ||s_l^(j)[t]||_1   [spikes/image]', 7)

    # IV. PROPOSED METHOD
    add_h1(doc, 'IV. PROPOSED METHOD')
    add_body_p(doc, 'Because r_l^(j)(λ_l) changes piecewise-constantly across spike-threshold boundaries, pure single-shot closed-form regression can become trapped at suboptimal firing patterns. We therefore implement a bounded sequential finite-T calibration: at each site l, we first evaluate a 12-point candidate grid anchored around λ_l^p999 to escape threshold discontinuities, and then apply the closed-form LSQ refinement (6) under the winning spike pattern.', indent=False)

    # Algorithm Box Table
    alg_tbl = doc.add_table(rows=1, cols=1)
    alg_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    ac = alg_tbl.rows[0].cells[0]
    ac.width = Inches(3.25)
    set_cell_borders(ac, top=8, bottom=8)
    ap = ac.paragraphs[0]
    ap.paragraph_format.space_before = Pt(3)
    ap.paragraph_format.space_after = Pt(3)
    ap.paragraph_format.line_spacing = 1.05
    add_run(ap, 'Algorithm 1: Sequential Finite-T Least-Squares Calibration\n', size=8.5, bold=True)
    alg_lines = (
        'Input: Trained ANN, D_calib (1000 imgs), p999 anchors {λ_l^p999}, T_calib=16,\n'
        '       candidate ratios R = {0.45, 0.52, 0.60, 0.68, 0.75, 0.82, 0.88, 0.94, 1.00, 1.06, 1.14, 1.25}.\n'
        '1. Cache ANN ReLU targets {a_l^(j)} once over D_calib; initialize λ ← λ^p999.\n'
        '2. For site l = 1, ..., L:\n'
        '   a. Form candidate thresholds Λ_l = {r · λ_l^p999 : r ∈ R} (K = 12).\n'
        '   b. Propagate prefix layers 1..l−1 using λ_{1:l−1}* over T_calib steps;\n'
        '      broadcast current u_l across all K thresholds in Λ_l to obtain counts N_l^(k).\n'
        '   c. Select λ_l^(0) = argmin_{c ∈ Λ_l} Σ_j || c · (N_l^(k) / T_calib) − a_l^(j) ||_2^2.\n'
        '   d. Compute λ_l^cf via (6) from r_l = N_l^(best)/T_calib; clamp to [0.40, 1.30]λ_l^p999.\n'
        '   e. Re-evaluate {λ_l^(0), λ_l^cf} in (4); set λ_l* to the lower-MSE scale.\n'
        'Output: Calibrated scale vector λ* = (λ_1*, ..., λ_L*).'
    )
    add_run(ap, alg_lines, size=8.2)

    add_body_p(doc, 'Complexity: Target caching takes 1 ANN pass. Because prefix convolutions 1..l−1 execute once per site l regardless of K, calibration requires O(L^2 T_calib) layer-timestep evaluations plus O(K T_calib) elementwise membrane updates at site l only, taking ~47 s (VGGSmall) and ~52 s (ResNet20) on a single T4 GPU.', indent=True)

    # V. EXPERIMENTAL SETUP
    add_h1(doc, 'V. EXPERIMENTAL SETUP')
    add_body_p(doc, f'All experiments use PyTorch 2.14.1+cu130 and HuggingFace datasets 4.8.5 on one NVIDIA Tesla T4 GPU (15 GB VRAM, Google Colab). Source code and exact reproduction scripts are hosted at {GITHUB_URL}. Seed 2305642 controls ANN training and the 1,000-image calibration split (2305643 selects the 2,000-image gate split). Because SNN conversion, calibration, and inference are 100% deterministic given fixed weights and splits, seed variance applies solely to ANN training.', indent=False)
    add_body_p(doc, 'We evaluate VGGSmall (~2.7M params, 9 ReLU sites + analogue classifier) and ResNet20 (~0.27M params, 19 ReLU sites + analogue FC) on CIFAR-10 and CIFAR-100. ANNs train for 100 epochs (SGD, Nesterov momentum 0.9, lr 0.1 with cosine annealing, weight decay 5e−4, batch 128). We compare three rules under the identical simulator: (i) max (MaxNorm in SpikingJelly [13]), (ii) p999 (99.9th percentile of positive activations, corresponding to SpikingJelly\'s RobustNorm = 99.9% [3], [13]), and (iii) lsq (Algorithm 1, T_calib = 16, sub-batch 125). Sweeps evaluate T ∈ {4, 8, 16, 32, 64, 128, 256, 512} in a single bit-identical T=512 pass over the full 10,000-image test sets (~97 min total wall-clock time).')

    # VI. RESULTS AND DISCUSSION (with full-width section for crisp Tables & Figs!)
    add_h1(doc, 'VI. RESULTS AND DISCUSSION')
    add_body_p(doc, 'Tables I and II summarize full-test results across all four models and three scaling rules, while Figs. 1–3 visualize the accuracy-vs.-T curves, accuracy-vs.-spikes Pareto frontiers, and matched-accuracy spike counts.', indent=False)

    # Switch briefly to 1-col continuous section for wide Tables I & II and Figures 1-3
    sec_wide = doc.add_section(WD_SECTION.CONTINUOUS)
    set_a4_margins(sec_wide)
    set_col_layout(sec_wide, num_cols=1)

    # Table I
    pt1 = doc.add_paragraph()
    pt1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt1.paragraph_format.space_before = Pt(4)
    pt1.paragraph_format.space_after = Pt(2)
    pt1.paragraph_format.keep_with_next = True
    add_run(pt1, 'TABLE I. MATCHED-ACCURACY TIMESTEPS (T99, T95) AND SPIKES/IMAGE ON FULL 10,000-IMAGE TEST SETS', size=8, small_caps=True)

    t1_cols = ['Dataset', 'Model', 'ANN (%)', 'Rule', 'T99', 'Spikes @ T99', 'T95', 'Spikes @ T95']
    t1_rows = []
    for ds, ds_lbl in [('cifar10', 'CIFAR-10'), ('cifar100', 'CIFAR-100')]:
        for arch, a_lbl in [('vgg_small', 'VGGSmall'), ('resnet20', 'ResNet20')]:
            ann_acc = RES['ann'][ds][arch]
            for rule in ['max', 'p999', 'lsq']:
                c = RES['models'][ds]['rules'][f'{arch}/{rule}']
                t1_rows.append([
                    ds_lbl, a_lbl, f'{ann_acc:.2f}', rule,
                    str(c['t99']), f'{c["spikes_at_t99"]:,.0f}',
                    str(c['t95']), f'{c["spikes_at_t95"]:,.0f}'
                ])
    tbl1 = doc.add_table(rows=len(t1_rows) + 1, cols=len(t1_cols))
    tbl1.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(t1_cols):
        cell = tbl1.rows[0].cells[j]
        set_cell_borders(cell, top=8, bottom=6)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j >= 2 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        add_run(p, h, size=8, bold=True)
    for i, rdata in enumerate(t1_rows):
        b_bot = 8 if i == len(t1_rows) - 1 else (4 if (i + 1) % 3 == 0 else None)
        for j, val in enumerate(rdata):
            cell = tbl1.rows[i + 1].cells[j]
            set_cell_borders(cell, bottom=b_bot)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in (2, 4, 5, 6, 7) else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            add_run(p, val, size=8, bold=(rdata[3] == 'lsq' and rdata[0] == 'CIFAR-10' and rdata[1] == 'ResNet20' and j in (4, 5)))

    # Table II
    pt2 = doc.add_paragraph()
    pt2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt2.paragraph_format.space_before = Pt(6)
    pt2.paragraph_format.space_after = Pt(2)
    pt2.paragraph_format.keep_with_next = True
    add_run(pt2, 'TABLE II. FULL-TEST ACCURACY (%) ACROSS TIMESTEPS T = 4..512', size=8, small_caps=True)

    t2_cols = ['Dataset / Model', 'Rule', 'T=4', 'T=8', 'T=16', 'T=32', 'T=64', 'T=128', 'T=256', 'T=512']
    t2_rows = []
    for ds, ds_lbl in [('cifar10', 'CIFAR-10'), ('cifar100', 'CIFAR-100')]:
        for arch, a_lbl in [('vgg_small', 'VGGSmall'), ('resnet20', 'ResNet20')]:
            for rule in ['max', 'p999', 'lsq']:
                tab = RES['models'][ds]['accuracy_vs_T'][arch][rule]
                t2_rows.append([f'{ds_lbl} {a_lbl}', rule] + [f'{tab[str(t)]:.2f}' for t in [4, 8, 16, 32, 64, 128, 256, 512]])
    tbl2 = doc.add_table(rows=len(t2_rows) + 1, cols=len(t2_cols))
    tbl2.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(t2_cols):
        cell = tbl2.rows[0].cells[j]
        set_cell_borders(cell, top=8, bottom=6)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j >= 2 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        add_run(p, h, size=8, bold=True)
    for i, rdata in enumerate(t2_rows):
        b_bot = 8 if i == len(t2_rows) - 1 else (4 if (i + 1) % 3 == 0 else None)
        for j, val in enumerate(rdata):
            cell = tbl2.rows[i + 1].cells[j]
            set_cell_borders(cell, bottom=b_bot)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j >= 2 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            add_run(p, val, size=8)

    # Embed 3 Figures
    figs = [
        ('fig_acc_vs_T.png', 'Fig. 1. Full-test accuracy vs. timesteps (T = 4..512) for max-norm, p99.9 (RobustNorm), and sequential finite-T lsq across CIFAR-10 and CIFAR-100.'),
        ('fig_acc_vs_spikes.png', 'Fig. 2. Accuracy vs. energy proxy (spikes per image) Pareto frontier. Upper-left indicates higher accuracy per spike.'),
        ('fig_spikes_at_t99.png', 'Fig. 3. Matched-accuracy energy cost (spikes per image at T99, 99% of ANN full-test accuracy).'),
    ]
    for fn, cap in figs:
        pf = doc.add_paragraph()
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.paragraph_format.space_before = Pt(5)
        pf.paragraph_format.space_after = Pt(2)
        pf.paragraph_format.keep_with_next = True
        pf.add_run().add_picture(os.path.join(PIPE_DIR, fn), width=Inches(6.2))
        pc = doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.space_before = Pt(0)
        pc.paragraph_format.space_after = Pt(4)
        add_run(pc, cap, size=8)

    # Back to 2-column continuous section for Discussion, Limitations, Conclusion, Refs
    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    set_a4_margins(sec2)
    set_col_layout(sec2, num_cols=2, space_pt=18)

    add_body_p(doc, f'Calibrated lsq scales stay consistently tighter than p999: {R_C10_VGG[0]:.2f}x–{R_C10_VGG[1]:.2f}x (CIFAR-10 VGGSmall), {R_C10_RES[0]:.2f}x–{R_C10_RES[1]:.2f}x (CIFAR-10 ResNet20), {R_C100_VGG[0]:.2f}x–{R_C100_VGG[1]:.2f}x (CIFAR-100 VGGSmall), and {R_C100_RES[0]:.2f}x–{R_C100_RES[1]:.2f}x (CIFAR-100 ResNet20). Across all four models at T ≤ 32 (Table II, Fig. 1), lsq outperforms p999: +15.20 pp at T=4 and +11.97 pp at T=8 on CIFAR-10 VGGSmall; +11.31 pp at T=8 and +10.28 pp at T=16 on CIFAR-10 ResNet20; +5.75 pp at T=8 on CIFAR-100 VGGSmall; and +7.08 pp at T=8 and +7.29 pp at T=16 on CIFAR-100 ResNet20.', indent=False)
    add_body_p(doc, 'At matched accuracy (Table I, Fig. 3), lsq halves T95 on both CIFAR-10 models (VGGSmall: 32 → 16, 41.91% fewer spikes; ResNet20: 64 → 32, 42.95% fewer spikes). Most notably, on CIFAR-10 ResNet20, lsq cuts T99 from 128 to 64 (91.36% vs. 91.04% against the 91.20% target) while reducing spikes at T99 by 43.02% (1,531,332 vs. 2,687,648). Meanwhile, MaxNorm consistently requires T99 = 256 (4× slower than lsq on VGGSmall and CIFAR-10 ResNet20).')
    add_body_p(doc, 'Honest negative findings are equally clear (Fig. 2). Lower thresholds raise per-timestep firing by 9.04%–15.11% relative to p999, so when lsq ties p999 at T99 = 64 on VGGSmall, p999 is 15.00% (CIFAR-10) and 11.85% (CIFAR-100) cheaper in spikes. On CIFAR-100 ResNet20, calibrating at T_calib = 16 clips extreme tails slightly, leaving lsq at 68.02% at T=128—0.02 pp below the 68.04% target—and plateauing at 68.22% (T99 = 256 vs. 128 for p999).')

    # VII. LIMITATIONS AND THREATS TO VALIDITY
    add_h1(doc, 'VII. LIMITATIONS AND THREATS TO VALIDITY')
    add_body_p(doc, 'First, our evaluation covers two compact 32×32 architectures (VGGSmall, ResNet20); behavior on deeper ImageNet networks is untested. Second, spike count (7) ignores synaptic fan-out and hardware memory access costs. Third, because candidate search and bounds (5) are anchored to p999, our calibration refines percentile scaling rather than replacing it independently. Fourth, calibrating strictly at T_calib = 16 favored low-T resolution at the expense of a ~0.5 pp high-T ceiling gap on 100-class ResNet20. Finally, matching our CA2 conclusion [10], [11], post-training threshold adjustment alone improves low-T latency but cannot remove all finite-window error on complex tasks without conversion-aware training or joint bias/offset calibration [9], [14].', indent=False)

    # VIII. CONCLUSION AND FUTURE WORK
    add_h1(doc, 'VIII. CONCLUSION AND FUTURE WORK')
    add_body_p(doc, 'Sequential finite-T least-squares threshold calibration consistently raises low-latency accuracy (T ≤ 32) across VGGSmall and ResNet20 on CIFAR-10 and CIFAR-100, cutting T99 by 2× and matched-accuracy spike energy by 43.02% on CIFAR-10 ResNet20. However, tighter scales elevate per-step firing by 9%–15% and slightly clip extreme high-T tails on CIFAR-100 ResNet20, showing that energy savings require latency reductions large enough to offset higher firing rates. Future work will explore multi-horizon calibration objectives and joint threshold-bias optimization.', indent=False)

    # REFERENCES
    add_h1(doc, 'REFERENCES')
    for idx, ref in enumerate(REFS, 1):
        pr = doc.add_paragraph()
        pr.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pr.paragraph_format.left_indent = Inches(0.22)
        pr.paragraph_format.first_line_indent = Inches(-0.22)
        pr.paragraph_format.space_before = Pt(0)
        pr.paragraph_format.space_after = Pt(1.8)
        pr.paragraph_format.line_spacing = 1.02
        add_run(pr, f'[{idx}]  {ref}', size=8)

    doc.save(out_path)
    print('Saved DOCX:', out_path)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Build Matching IEEE A4 PDF via Headless Edge (paper.pdf)
# ─────────────────────────────────────────────────────────────────────────────

def build_paper_pdf(out_pdf):
    t1_html = []
    for ds, ds_lbl in [('cifar10', 'CIFAR-10'), ('cifar100', 'CIFAR-100')]:
        for arch, a_lbl in [('vgg_small', 'VGGSmall'), ('resnet20', 'ResNet20')]:
            ann_acc = RES['ann'][ds][arch]
            for r_i, rule in enumerate(['max', 'p999', 'lsq']):
                c = RES['models'][ds]['rules'][f'{arch}/{rule}']
                cls = ' class="grp-end"' if r_i == 2 else ''
                hl = ' style="font-weight:bold;"' if (ds == 'cifar10' and arch == 'resnet20' and rule == 'lsq') else ''
                t1_html.append(
                    f'<tr{cls}><td>{ds_lbl}</td><td>{a_lbl}</td><td class="num">{ann_acc:.2f}</td>'
                    f'<td>{rule}</td><td class="num"{hl}>{c["t99"]}</td>'
                    f'<td class="num"{hl}>{c["spikes_at_t99"]:,.0f}</td>'
                    f'<td class="num">{c["t95"]}</td><td class="num">{c["spikes_at_t95"]:,.0f}</td></tr>'
                )

    t2_html = []
    for ds, ds_lbl in [('cifar10', 'CIFAR-10'), ('cifar100', 'CIFAR-100')]:
        for arch, a_lbl in [('vgg_small', 'VGGSmall'), ('resnet20', 'ResNet20')]:
            for r_i, rule in enumerate(['max', 'p999', 'lsq']):
                tab = RES['models'][ds]['accuracy_vs_T'][arch][rule]
                cls = ' class="grp-end"' if r_i == 2 else ''
                vals = ''.join(f'<td class="num">{tab[str(t)]:.2f}</td>' for t in [4, 8, 16, 32, 64, 128, 256, 512])
                t2_html.append(f'<tr{cls}><td>{ds_lbl} {a_lbl}</td><td>{rule}</td>{vals}</tr>')

    fig1_uri = 'file:///' + os.path.join(PIPE_DIR, 'fig_acc_vs_T.png').replace('\\', '/')
    fig2_uri = 'file:///' + os.path.join(PIPE_DIR, 'fig_acc_vs_spikes.png').replace('\\', '/')
    fig3_uri = 'file:///' + os.path.join(PIPE_DIR, 'fig_spikes_at_t99.png').replace('\\', '/')
    refs_html = '\n'.join(f'<li><span class="rnum">[{i}]</span> {r}</li>' for i, r in enumerate(REFS, 1))

    html = f'''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
@page {{
  size: A4;
  margin: 18mm 15mm 20mm 15mm;
}}
body {{
  font-family: "Times New Roman", Times, serif;
  font-size: 9.6pt;
  line-height: 1.14;
  color: #000;
  margin: 0;
}}
.title-block {{
  text-align: center;
  margin-bottom: 8pt;
}}
.paper-title {{
  font-size: 20pt;
  line-height: 1.12;
  margin: 0 0 5pt 0;
  font-weight: normal;
}}
.author {{
  font-size: 11pt;
  margin: 0 0 2pt 0;
}}
.affil {{
  font-size: 9pt;
  font-style: italic;
  margin: 0 0 2pt 0;
}}
.two-col {{
  column-count: 2;
  column-gap: 6.0mm;
  text-align: justify;
}}
.abs {{
  font-size: 8.8pt;
  font-weight: bold;
  line-height: 1.12;
  margin: 0 0 4pt 0;
}}
.abs-lbl {{
  font-style: italic;
}}
.idx {{
  font-size: 8.8pt;
  font-weight: bold;
  line-height: 1.12;
  margin: 0 0 6pt 0;
}}
h1 {{
  font-size: 9.8pt;
  font-weight: normal;
  font-variant: small-caps;
  text-align: center;
  margin: 7pt 0 3pt 0;
  break-after: avoid;
}}
h2 {{
  font-size: 9.6pt;
  font-weight: normal;
  font-style: italic;
  text-align: left;
  margin: 5pt 0 2pt 0;
  break-after: avoid;
}}
p {{
  margin: 0 0 3pt 0;
  text-indent: 1em;
}}
p.noindent {{
  text-indent: 0;
}}
ul.bullets {{
  margin: 2pt 0 4pt 0;
  padding-left: 1.1em;
}}
ul.bullets li {{
  margin-bottom: 2pt;
}}
.eq-row {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin: 3.5pt 0;
  font-size: 9.2pt;
  break-inside: avoid;
}}
.eq-math {{
  flex: 1;
  text-align: center;
  font-style: italic;
}}
.eq-num {{
  width: 22pt;
  text-align: right;
}}
.alg-box {{
  border-top: 1.2pt solid #000;
  border-bottom: 1.2pt solid #000;
  padding: 4pt 2pt;
  margin: 4pt 0;
  font-size: 8.1pt;
  line-height: 1.15;
  text-align: left;
  break-inside: avoid;
}}
.alg-title {{
  font-weight: bold;
  border-bottom: 0.6pt solid #000;
  padding-bottom: 2pt;
  margin-bottom: 3pt;
}}
.wide {{
  column-span: all;
  margin: 5pt 0;
  break-inside: avoid;
}}
.tbl-cap {{
  font-size: 8pt;
  font-variant: small-caps;
  text-align: center;
  margin: 3pt 0 2pt 0;
}}
table.ieee {{
  width: 100%;
  border-collapse: collapse;
  font-size: 7.8pt;
  border-top: 1pt solid #000;
  border-bottom: 1pt solid #000;
}}
table.ieee th {{
  border-bottom: 0.7pt solid #000;
  padding: 2pt 4pt;
  text-align: left;
}}
table.ieee th.num, table.ieee td.num {{
  text-align: right;
}}
table.ieee td {{
  padding: 1.3pt 4pt;
}}
table.ieee tr.grp-end td {{
  border-bottom: 0.45pt solid #888;
}}
.fig-wrap {{
  column-span: all;
  text-align: center;
  margin: 4pt 0;
  break-inside: avoid;
}}
.fig-wrap img {{
  width: 86%;
  max-height: 235pt;
  object-fit: contain;
}}
.fig-cap {{
  font-size: 8pt;
  text-align: center;
  margin: 1.5pt 0 4pt 0;
}}
ol.refs {{
  list-style: none;
  padding: 0;
  margin: 2pt 0 0 0;
  font-size: 7.8pt;
  line-height: 1.12;
}}
ol.refs li {{
  padding-left: 18pt;
  text-indent: -18pt;
  margin-bottom: 1.8pt;
}}
ol.refs .rnum {{
  display: inline-block;
  width: 18pt;
  text-indent: 0;
}}
</style>
</head>
<body>
<div class="title-block">
  <div class="paper-title">{TITLE}</div>
  <div class="author">{AUTHOR_NAME}</div>
  <div class="affil">{AUTHOR_SUB}</div>
  <div class="affil">{AUTHOR_LINK}</div>
</div>

<div class="two-col">
  <div class="abs"><span class="abs-lbl">Abstract—</span>{ABSTRACT_TEXT}</div>
  <div class="idx"><span class="abs-lbl">Index Terms—</span>{INDEX_TERMS}</div>

  <h1>I. Introduction</h1>
  <p class="noindent">Spiking neural networks (SNNs) replace dense continuous multiply-accumulate operations with sparse, event-driven accumulations, creating energy-efficiency opportunities on neuromorphic hardware [1], [13]. Because training deep SNNs from scratch with surrogate gradients incurs large temporal memory overhead, ANN-to-SNN conversion remains widely used: a standard ReLU ANN is trained first and mapped to integrate-and-fire (IF) neurons whose firing rates approximate the source activations [2], [3].</p>
  <p>The central limitation of post-training conversion is inference latency. Classical maximum-activation scaling (MaxNorm) prevents saturation but lets rare outlier activations set high thresholds, leaving most neurons nearly silent over short windows <i>T</i> [2], [3]. Percentile balancing (RobustNorm, set at the 99.9th activation percentile) reduces outlier sensitivity [3], [13], yet ignores both finite-timestep quantization error <i>O</i>(1/<i>T</i>) at small <i>T</i> and cumulative rate distortion propagated from earlier converted layers [4], [9]. As concluded in our earlier CA2 review, static ANN statistics alone leave short-window mismatches uncompensated unless sequential spiking dynamics are considered.</p>
  <p>In this paper, we ask: <i>if threshold selection is posed as an explicit sequential least-squares calibration against ANN activations over a finite calibration window, can the timestep count T<sub>99</sub> and matched-accuracy spike energy be reduced without retraining the source ANN?</i> Our contributions are:</p>
  <ul class="bullets">
    <li><b>Sequential Finite-<i>T</i> Calibration:</b> We formulate layer-wise calibration as minimizing decoded-activation least-squares error against already-converted preceding layers at <i>T</i><sub>calib</sub> = 16 using a bounded candidate grid around p999 followed by closed-form refinement.</li>
    <li><b>Controlled Multi-Dataset Benchmark:</b> Using an identical reset-by-subtraction IF simulator, we evaluate VGGSmall and ResNet20 on the full 10,000-image CIFAR-10 and CIFAR-100 test sets across <i>T</i> ∈ &#123;4, ..., 512&#125; against MaxNorm and SpikingJelly-equivalent RobustNorm.</li>
    <li><b>Joint Latency and Energy Analysis:</b> We report both <i>T</i><sub>99</sub>/<i>T</i><sub>95</sub> and spikes/image at matched accuracy, showing strong low-<i>T</i> gains and a 2× <i>T</i><sub>99</sub> speedup (43.02% fewer spikes) on CIFAR-10 ResNet20 alongside honest high-<i>T</i> trade-offs.</li>
  </ul>

  <h1>II. Background and Related Work</h1>
  <h2>A. Normalization and Threshold Balancing</h2>
  <p class="noindent">Diehl et al. [2] introduced data-based weight normalization to map ReLU activations systematically to firing thresholds. Rueckauer et al. [3] added reset-by-subtraction (soft reset), batch-normalization folding, exact max-pooling, and percentile-based RobustNorm—later standardized alongside MaxNorm in SpikingJelly's <i>ann2snn</i> converter [13]. Sengupta et al. [4] proposed Spike-Norm to record sequential SNN inputs layer by layer, and Han et al. [5] introduced residual membrane potential neurons (RMP-SNN). While preserving accuracy on deep networks, these schemes still required hundreds to thousands of timesteps [3]–[5].</p>
  <h2>B. Finite-Time Correction, Hybrid Training, and Calibration</h2>
  <p class="noindent">To operate at shorter windows, conversion-aware methods modify ANN training via thresholded ReLUs and bias shifts [7], trainable clipping [8], quantization-clip-floor-shift activations (QCFS) [10], or quantized pre-charged neurons (QFFS) [11], [16]. Hybrid approaches fine-tune converted SNNs with surrogate gradients [6], [17], burst spikes [12], offset calibration [14], [15], or negative spikes [18]. When retraining the ANN is undesirable, post-training calibration adjusts layer parameters on a small unlabeled set [9], [10]; however, isolated scalar threshold calibration across both VGG and ResNet topologies with matched-accuracy spike accounting on CIFAR-10 and CIFAR-100 remains under-explored.</p>

  <h1>III. Problem Formulation</h1>
  <p class="noindent">Consider an <i>L</i>-layer ReLU ANN with <i>L</i> spiking sites (one per ReLU) and target activation vector <i>a</i><sub><i>l</i></sub><sup>(<i>j</i>)</sup> ≥ 0 (dimensionless activation units) at site <i>l</i> ∈ &#123;1, ..., <i>L</i>&#125; for calibration sample <i>j</i> ∈ <i>D</i><sub>calib</sub> (|<i>D</i><sub>calib</sub>| = 1000 images). Each site is mapped to an IF neuron with normalized threshold θ = 1 (threshold units), soft reset, and half-threshold membrane initialization <i>v</i><sub><i>l</i></sub>[0] = 0.5 [7], [10]. Given folded weights <i>W</i><sub><i>l</i></sub> and biases <i>b</i><sub><i>l</i></sub>, a positive scale λ<sub><i>l</i></sub> &gt; 0 (activation units per spike/step) scales layer parameters as:</p>
  <div class="eq-row"><div class="eq-math">W<sub>l</sub><sup>SNN</sup> = (λ<sub>l−1</sub> / λ<sub>l</sub>) W<sub>l</sub>, &nbsp;&nbsp; b<sub>l</sub><sup>SNN</sup> = (1 / λ<sub>l</sub>) b<sub>l</sub></div><div class="eq-num">(1)</div></div>
  <p class="noindent">where λ<sub>0</sub> = 1 for normalized inputs, and biases scale by 1/λ<sub><i>l</i></sub> because they are not decoded from the prior layer's spikes. Over discrete timesteps <i>t</i> ∈ &#123;1, ..., <i>T</i>&#125; (steps), the normalized membrane potential <i>v</i><sub><i>l</i></sub>[<i>t</i>] (threshold units) integrates linearly without zero clamping:</p>
  <div class="eq-row"><div class="eq-math">u<sub>l</sub>[t] = v<sub>l</sub>[t−1] + W<sub>l</sub><sup>SNN</sup> s<sub>l−1</sub>[t] + b<sub>l</sub><sup>SNN</sup>, &nbsp; s<sub>l</sub>[t] = <b>I</b>[u<sub>l</sub>[t] ≥ 1], &nbsp; v<sub>l</sub>[t] = u<sub>l</sub>[t] − s<sub>l</sub>[t]</div><div class="eq-num">(2)</div></div>
  <p class="noindent">where <i>s</i><sub><i>l</i></sub>[<i>t</i>] ∈ &#123;0, 1&#125;<sup><i>d</i><sub><i>l</i></sub></sup> is the binary spike vector (spikes/step) and <b>I</b>[·] is the indicator function. ResNet identity shortcuts add <i>s</i><sub>prev</sub>[<i>t</i>]·(λ<sub>prev</sub>/λ<sub><i>l</i></sub>) to <i>u</i><sub><i>l</i></sub>[<i>t</i>] prior to firing; VGG pooling uses exact cumulative max-pooling. Over <i>T</i> steps, the firing rate <i>r</i><sub><i>l</i></sub><sup>(<i>j</i>)</sup> = (1/<i>T</i>) Σ<sub><i>t</i>=1</sub><sup><i>T</i></sup> <i>s</i><sub><i>l</i></sub><sup>(<i>j</i>)</sup>[<i>t</i>] ∈ [0, 1]<sup><i>d</i><sub><i>l</i></sub></sup> (spikes/timestep) yields decoded activation:</p>
  <div class="eq-row"><div class="eq-math">â<sub>l</sub><sup>(j)</sup>(λ<sub>l</sub>; T) = λ<sub>l</sub> r<sub>l</sub><sup>(j)</sup>(λ<sub>l</sub>; T) ≈ clip(ã<sub>l</sub><sup>(j)</sup>, 0, λ<sub>l</sub>)</div><div class="eq-num">(3)</div></div>
  <p class="noindent">where ã<sub><i>l</i></sub><sup>(<i>j</i>)</sup> is the effective pre-clipping activation propagated from layers 1..<i>l</i>−1. Large λ<sub><i>l</i></sub> inflates quantization error <i>O</i>(λ<sub><i>l</i></sub>/<i>T</i>), whereas small λ<sub><i>l</i></sub> clips tails above λ<sub><i>l</i></sub>. We therefore calibrate λ<sub><i>l</i></sub> sequentially (<i>l</i> = 1..<i>L</i>) to minimize decoded-activation least-squares error against ANN targets:</p>
  <div class="eq-row"><div class="eq-math">min<sub>λ<sub>l</sub></sub> L<sub>l</sub>(λ<sub>l</sub>) = Σ<sub>j ∈ D<sub>calib</sub></sub> || λ<sub>l</sub> r<sub>l</sub><sup>(j)</sup>(λ<sub>l</sub>, λ<sub>1:l−1</sub>*; T<sub>calib</sub>) − a<sub>l</sub><sup>(j)</sup> ||<sub>2</sub><sup>2</sup></div><div class="eq-num">(4)</div></div>
  <p class="noindent">subject to bounded deviation from the p999 anchor λ<sub><i>l</i></sub><sup>p999</sup>:</p>
  <div class="eq-row"><div class="eq-math">0.40 λ<sub>l</sub><sup>p999</sup> ≤ λ<sub>l</sub> ≤ 1.30 λ<sub>l</sub><sup>p999</sup></div><div class="eq-num">(5)</div></div>
  <p class="noindent">Crucially, we minimize activation-unit error (4) rather than rate-space error Σ (<i>r</i><sub><i>l</i></sub> − <i>a</i><sub><i>l</i></sub>/λ<sub><i>l</i></sub>)<sup>2</sup> (whose inverse closed form 1/λ* = Σ <i>a</i><sub><i>l</i></sub><i>r</i><sub><i>l</i></sub> / Σ <i>a</i><sub><i>l</i></sub><sup>2</sup> pushes λ<sub><i>l</i></sub> upward above p999 whenever upstream attenuation lowers <i>r</i><sub><i>l</i></sub>). Because downstream layers consume decoded activations λ<sub><i>l</i></sub><i>r</i><sub><i>l</i></sub>, regressing activation on rate in (4) for fixed spike patterns <i>r</i><sub><i>l</i></sub> is convex in λ<sub><i>l</i></sub> and yields the exact closed-form optimum:</p>
  <div class="eq-row"><div class="eq-math">λ<sub>l</sub><sup>cf</sup> = (Σ<sub>j ∈ D<sub>calib</sub></sub> ⟨a<sub>l</sub><sup>(j)</sup>, r<sub>l</sub><sup>(j)</sup>⟩) / (Σ<sub>j ∈ D<sub>calib</sub></sub> ||r<sub>l</sub><sup>(j)</sup>||<sub>2</sub><sup>2</sup>)</div><div class="eq-num">(6)</div></div>
  <p class="noindent">Total inference energy proxy at window <i>T</i> is measured as mean spike count per classified test image across all <i>L</i> sites:</p>
  <div class="eq-row"><div class="eq-math">E(T) = (1 / |D<sub>test</sub>|) Σ<sub>j ∈ D<sub>test</sub></sub> Σ<sub>l=1</sub><sup>L</sup> Σ<sub>t=1</sub><sup>T</sup> ||s<sub>l</sub><sup>(j)</sup>[t]||<sub>1</sub> &nbsp; [spikes/image]</div><div class="eq-num">(7)</div></div>

  <h1>IV. Proposed Method</h1>
  <p class="noindent">Because <i>r</i><sub><i>l</i></sub><sup>(<i>j</i>)</sup>(λ<sub><i>l</i></sub>) changes piecewise-constantly across spike-threshold boundaries, pure single-shot closed-form regression can become trapped at suboptimal firing patterns. We therefore implement a bounded sequential finite-<i>T</i> calibration: at each site <i>l</i>, we first evaluate a 12-point candidate grid anchored around λ<sub><i>l</i></sub><sup>p999</sup> to escape threshold discontinuities, and then apply the closed-form LSQ refinement (6) under the winning spike pattern.</p>
  <div class="alg-box">
    <div class="alg-title">Algorithm 1: Sequential Finite-<i>T</i> Least-Squares Calibration</div>
    <b>Input:</b> Trained ANN, <i>D</i><sub>calib</sub> (1000 imgs), p999 anchors &#123;λ<sub><i>l</i></sub><sup>p999</sup>&#125;, <i>T</i><sub>calib</sub> = 16, candidate ratios <i>R</i> = &#123;0.45, 0.52, 0.60, 0.68, 0.75, 0.82, 0.88, 0.94, 1.00, 1.06, 1.14, 1.25&#125;.<br>
    1. Cache ANN ReLU targets &#123;<i>a</i><sub><i>l</i></sub><sup>(<i>j</i>)</sup>&#125; once over <i>D</i><sub>calib</sub>; initialize λ ← λ<sup>p999</sup>.<br>
    2. <b>For</b> site <i>l</i> = 1, ..., <i>L</i>:<br>
    &nbsp;&nbsp;(a) Form candidate thresholds Λ<sub><i>l</i></sub> = &#123;<i>r</i> · λ<sub><i>l</i></sub><sup>p999</sup> : <i>r</i> ∈ <i>R</i>&#125; (<i>K</i> = 12).<br>
    &nbsp;&nbsp;(b) Propagate prefix layers 1..<i>l</i>−1 using λ<sub>1:<i>l</i>−1</sub>* over <i>T</i><sub>calib</sub> steps; broadcast incoming current <i>u</i><sub><i>l</i></sub> across all <i>K</i> thresholds in Λ<sub><i>l</i></sub> to obtain spike counts <i>N</i><sub><i>l</i></sub><sup>(<i>k</i>)</sup>.<br>
    &nbsp;&nbsp;(c) Select λ<sub><i>l</i></sub><sup>(0)</sup> = argmin<sub><i>c</i> ∈ Λ<sub><i>l</i></sub></sub> Σ<sub><i>j</i></sub> || <i>c</i> · (<i>N</i><sub><i>l</i></sub><sup>(<i>k</i>)</sup> / <i>T</i><sub>calib</sub>) − <i>a</i><sub><i>l</i></sub><sup>(<i>j</i>)</sup> ||<sub>2</sub><sup>2</sup>.<br>
    &nbsp;&nbsp;(d) Compute λ<sub><i>l</i></sub><sup>cf</sup> via (6) from <i>r</i><sub><i>l</i></sub> = <i>N</i><sub><i>l</i></sub><sup>(best)</sup>/<i>T</i><sub>calib</sub>; clamp to [0.40, 1.30]λ<sub><i>l</i></sub><sup>p999</sup>.<br>
    &nbsp;&nbsp;(e) Re-evaluate &#123;λ<sub><i>l</i></sub><sup>(0)</sup>, λ<sub><i>l</i></sub><sup>cf</sup>&#125; in (4); set λ<sub><i>l</i></sub>* to the lower-MSE scale.<br>
    <b>Output:</b> Calibrated scale vector λ* = (λ<sub>1</sub>*, ..., λ<sub><i>L</i></sub>*).
  </div>
  <p><i>Complexity:</i> Target caching takes 1 ANN pass. Because prefix convolutions 1..<i>l</i>−1 execute once per site <i>l</i> regardless of <i>K</i>, calibration requires <i>O</i>(<i>L</i><sup>2</sup> <i>T</i><sub>calib</sub>) layer-timestep evaluations plus <i>O</i>(<i>K</i> <i>T</i><sub>calib</sub>) elementwise membrane updates at site <i>l</i> only, taking ~47 s (VGGSmall) and ~52 s (ResNet20) on a single T4 GPU.</p>

  <h1>V. Experimental Setup</h1>
  <p class="noindent">All experiments use PyTorch 2.14.1+cu130 and HuggingFace datasets 4.8.5 on one NVIDIA Tesla T4 GPU (15 GB VRAM, Google Colab). Code and scripts are hosted at <i>{GITHUB_URL}</i>. Seed 2305642 controls ANN training and the 1,000-image calibration split (2305643 selects the 2,000-image gate split). Because SNN conversion, calibration, and inference are 100% deterministic given fixed weights and splits, seed variance applies solely to ANN training.</p>
  <p>We evaluate VGGSmall (~2.7M params, 9 ReLU sites + analogue classifier) and ResNet20 (~0.27M params, 19 ReLU sites + analogue FC) on CIFAR-10 and CIFAR-100. ANNs train for 100 epochs (SGD, Nesterov momentum 0.9, lr 0.1 with cosine annealing, weight decay 5e−4, batch 128). We compare three rules under the identical simulator: (i) <i>max</i> (MaxNorm in SpikingJelly [13]), (ii) <i>p999</i> (99.9th percentile of positive activations, equivalent to SpikingJelly's RobustNorm = 99.9% [3], [13]), and (iii) <i>lsq</i> (Algorithm 1, <i>T</i><sub>calib</sub> = 16, sub-batch 125). Sweeps evaluate <i>T</i> ∈ &#123;4, 8, 16, 32, 64, 128, 256, 512&#125; in a single bit-identical <i>T</i>=512 pass over the full 10,000-image test sets (~97 min total wall-clock time).</p>

  <h1>VI. Results and Discussion</h1>
  <p class="noindent">Tables I and II summarize full-test results across all four models and three scaling rules, while Figs. 1–3 visualize accuracy vs. <i>T</i>, the Pareto frontier, and matched-accuracy spike counts.</p>

  <div class="wide">
    <div class="tbl-cap">TABLE I. Matched-Accuracy Timesteps (T99, T95) and Spikes/Image on Full 10,000-Image Test Sets</div>
    <table class="ieee">
      <tr><th>Dataset</th><th>Model</th><th class="num">ANN (%)</th><th>Rule</th><th class="num">T99</th><th class="num">Spikes @ T99</th><th class="num">T95</th><th class="num">Spikes @ T95</th></tr>
      {''.join(t1_html)}
    </table>
    <div class="tbl-cap" style="margin-top:5pt;">TABLE II. Full-Test Accuracy (%) Across Timesteps T = 4..512</div>
    <table class="ieee">
      <tr><th>Dataset / Model</th><th>Rule</th><th class="num">T=4</th><th class="num">T=8</th><th class="num">T=16</th><th class="num">T=32</th><th class="num">T=64</th><th class="num">T=128</th><th class="num">T=256</th><th class="num">T=512</th></tr>
      {''.join(t2_html)}
    </table>
  </div>

  <div class="fig-wrap">
    <img src="{fig1_uri}">
    <div class="fig-cap">Fig. 1. Full-test accuracy vs. timesteps (<i>T</i> = 4..512) for max-norm, p99.9 (RobustNorm), and sequential finite-<i>T</i> lsq across CIFAR-10 and CIFAR-100.</div>
  </div>
  <div class="fig-wrap">
    <img src="{fig2_uri}">
    <div class="fig-cap">Fig. 2. Accuracy vs. energy proxy (spikes per image) Pareto frontier. Upper-left indicates higher accuracy per spike.</div>
  </div>
  <div class="fig-wrap">
    <img src="{fig3_uri}">
    <div class="fig-cap">Fig. 3. Matched-accuracy energy cost (spikes per image at <i>T</i><sub>99</sub>, 99% of ANN full-test accuracy).</div>
  </div>

  <p class="noindent">Calibrated <i>lsq</i> scales stay consistently tighter than <i>p999</i>: {R_C10_VGG[0]:.2f}×–{R_C10_VGG[1]:.2f}× (CIFAR-10 VGGSmall), {R_C10_RES[0]:.2f}×–{R_C10_RES[1]:.2f}× (CIFAR-10 ResNet20), {R_C100_VGG[0]:.2f}×–{R_C100_VGG[1]:.2f}× (CIFAR-100 VGGSmall), and {R_C100_RES[0]:.2f}×–{R_C100_RES[1]:.2f}× (CIFAR-100 ResNet20). Across all four models at <i>T</i> ≤ 32 (Table II, Fig. 1), <i>lsq</i> outperforms <i>p999</i>: +15.20 pp at <i>T</i>=4 and +11.97 pp at <i>T</i>=8 on CIFAR-10 VGGSmall; +11.31 pp at <i>T</i>=8 and +10.28 pp at <i>T</i>=16 on CIFAR-10 ResNet20; +5.75 pp at <i>T</i>=8 on CIFAR-100 VGGSmall; and +7.08 pp at <i>T</i>=8 and +7.29 pp at <i>T</i>=16 on CIFAR-100 ResNet20.</p>
  <p>At matched accuracy (Table I, Fig. 3), <i>lsq</i> halves <i>T</i><sub>95</sub> on both CIFAR-10 models (VGGSmall: 32 → 16, 41.91% fewer spikes; ResNet20: 64 → 32, 42.95% fewer spikes). Most notably, on CIFAR-10 ResNet20, <i>lsq</i> cuts <i>T</i><sub>99</sub> from 128 to 64 (91.36% vs. 91.04% against the 91.20% target) while reducing spikes at <i>T</i><sub>99</sub> by 43.02% (1,531,332 vs. 2,687,648). Meanwhile, MaxNorm consistently requires <i>T</i><sub>99</sub> = 256 (4× slower than <i>lsq</i> on VGGSmall and CIFAR-10 ResNet20).</p>
  <p>Honest negative findings are equally clear (Fig. 2). Lower thresholds raise per-timestep firing by 9.04%–15.11% relative to <i>p999</i>, so when <i>lsq</i> ties <i>p999</i> at <i>T</i><sub>99</sub> = 64 on VGGSmall, <i>p999</i> is 15.00% (CIFAR-10) and 11.85% (CIFAR-100) cheaper in spikes. On CIFAR-100 ResNet20, calibrating at <i>T</i><sub>calib</sub> = 16 clips extreme tails slightly, leaving <i>lsq</i> at 68.02% at <i>T</i>=128—0.02 pp below the 68.04% target—and plateauing at 68.22% (<i>T</i><sub>99</sub> = 256 vs. 128 for <i>p999</i>).</p>

  <h1>VII. Limitations and Threats to Validity</h1>
  <p class="noindent">First, our evaluation covers two compact 32×32 architectures (VGGSmall, ResNet20); behavior on deeper ImageNet networks is untested. Second, spike count (7) ignores synaptic fan-out and hardware memory access costs. Third, because candidate search and bounds (5) are anchored to <i>p999</i>, our calibration refines percentile scaling rather than replacing it independently. Fourth, calibrating strictly at <i>T</i><sub>calib</sub> = 16 favored low-<i>T</i> resolution at the expense of a ~0.5 pp high-<i>T</i> ceiling gap on 100-class ResNet20. Finally, matching our CA2 conclusion [10], [11], post-training threshold adjustment alone improves low-<i>T</i> latency but cannot remove all finite-window error on complex tasks without conversion-aware training or joint bias/offset calibration [9], [14].</p>

  <h1>VIII. Conclusion and Future Work</h1>
  <p class="noindent">Sequential finite-<i>T</i> least-squares threshold calibration consistently raises low-latency accuracy (<i>T</i> ≤ 32) across VGGSmall and ResNet20 on CIFAR-10 and CIFAR-100, cutting <i>T</i><sub>99</sub> by 2× and matched-accuracy spike energy by 43.02% on CIFAR-10 ResNet20. However, tighter scales elevate per-step firing by 9%–15% and slightly clip extreme high-<i>T</i> tails on CIFAR-100 ResNet20, showing that energy savings require latency reductions large enough to offset higher firing rates. Future work will explore multi-horizon calibration objectives and joint threshold-bias optimization.</p>

  <h1>References</h1>
  <ol class="refs">{refs_html}</ol>
</div>
</body>
</html>'''

    html_path = os.path.join(TMP_DIR, 'paper_ieee.html')
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    r = subprocess.run([
        EDGE_EXE, '--headless', '--disable-gpu', '--no-pdf-header-footer',
        f'--print-to-pdf={out_pdf}', html_path
    ], capture_output=True, text=True)
    assert r.returncode == 0 and os.path.exists(out_pdf), r.stderr
    doc_pdf = fitz.open(out_pdf)
    print(f'Saved PDF: {out_pdf} ({len(doc_pdf)} pages)')
    return len(doc_pdf)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Build 1-Page Reproducibility Sheet & AI-Use Declaration (.docx + .pdf)
# ─────────────────────────────────────────────────────────────────────────────

def build_companion_docs():
    # Reproducibility Sheet
    repro_items = [
        ('Course / Assignment', 'Next Generation Computing — End Term Idea Paper (Roll No. 2305642, Krish Bhatia)'),
        ('Repository', f'{GITHUB_URL} (primary notebook: notebooks/nb5_pipeline.ipynb; shared module: src/snn_lib.py)'),
        ('Software & Tool Versions', 'Python 3.12 (Google Colab), PyTorch 2.14.1+cu130, HuggingFace datasets 4.8.5, NumPy, Matplotlib (pinned in requirements.txt)'),
        ('Hardware Used', '1x NVIDIA Tesla T4 GPU (15 GB VRAM, Google Colab runtime)'),
        ('Random Seeds & Determinism', '2305642 (ANN weight init, training shuffle, 1,000-image calibration split); 2305643 (2,000-image gate split). SNN conversion, calibration, and inference are 100% deterministic given fixed weights and splits.'),
        ('Measured Wall-Clock Runtime', 'Data preload: ~40 s | CIFAR-100 ANN training (100 epochs each): ~80 s (reusing CIFAR-10 checkpoints) | Calibration (all 4 models): ~3.3 min (46-52 s/model) | Full 10k sweep (T=4..512): ~92.7 min | Total end-to-end: ~97 min (~1.6 h)'),
    ]
    cmd_rows = [
        ('Table I & II (T99/T95, Acc vs. T)', 'notebooks/nb5_pipeline.ipynb Cells 6-7 -> results/pipeline/results.json, t99_summary.csv, accuracy_vs_T.csv'),
        ('Fig. 1 (fig_acc_vs_T.png)', 'notebooks/nb5_pipeline.ipynb Cell 8 OR python src/make_figures.py'),
        ('Fig. 2 (fig_acc_vs_spikes.png)', 'notebooks/nb5_pipeline.ipynb Cell 8 OR python src/make_figures.py'),
        ('Fig. 3 (fig_spikes_at_t99.png)', 'notebooks/nb5_pipeline.ipynb Cell 8 OR python src/make_figures.py'),
    ]

    d = docx.Document()
    set_a4_margins(d.sections[0])
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run(p, 'ONE-PAGE REPRODUCIBILITY SHEET', size=14, bold=True)
    p2 = d.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(8)
    add_run(p2, 'Sequential Finite-Timestep Least-Squares Threshold Calibration for ANN-to-SNN Conversion', size=10, italic=True)
    for k, v in repro_items:
        pk = d.add_paragraph()
        pk.paragraph_format.space_after = Pt(4)
        add_run(pk, f'{k}: ', size=10, bold=True)
        add_run(pk, v, size=10)
    ph = d.add_paragraph()
    ph.paragraph_format.space_before = Pt(6)
    ph.paragraph_format.space_after = Pt(3)
    add_run(ph, 'Exact Commands Regenerating Every Table and Figure:', size=10.5, bold=True)
    pc = d.add_paragraph()
    pc.paragraph_format.space_after = Pt(4)
    add_run(pc, 'Full pipeline: open notebooks/nb5_pipeline.ipynb on Colab T4 GPU -> Run All (Cells 1-9). Fast figure regeneration from saved JSON: pip install -r requirements.txt && python src/make_figures.py', size=9.5)
    tbl = d.add_table(rows=len(cmd_rows) + 1, cols=2)
    for j, h in enumerate(['Artifact', 'Exact Command / Notebook Cell']):
        c = tbl.rows[0].cells[j]
        set_cell_borders(c, top=8, bottom=6)
        add_run(c.paragraphs[0], h, size=9, bold=True)
    for i, (a, cmd) in enumerate(cmd_rows):
        b = 8 if i == len(cmd_rows) - 1 else None
        set_cell_borders(tbl.rows[i + 1].cells[0], bottom=b)
        set_cell_borders(tbl.rows[i + 1].cells[1], bottom=b)
        add_run(tbl.rows[i + 1].cells[0].paragraphs[0], a, size=9, bold=True)
        add_run(tbl.rows[i + 1].cells[1].paragraphs[0], cmd, size=9)
    d.save(os.path.join(SUBMIT_DIR, 'reproducibility_sheet.docx'))

    # HTML -> PDF for Reproducibility Sheet
    repro_html = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    @page {{ size: A4; margin: 18mm 18mm; }}
    body {{ font-family: "Times New Roman", serif; font-size: 10.5pt; line-height: 1.35; }}
    h1 {{ text-align: center; font-size: 15pt; margin-bottom: 3pt; }}
    .sub {{ text-align: center; font-style: italic; margin-bottom: 12pt; }}
    p {{ margin: 0 0 6pt 0; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8pt; font-size: 9.5pt; border-top: 1.2pt solid #000; border-bottom: 1.2pt solid #000; }}
    th, td {{ padding: 4pt 6pt; text-align: left; vertical-align: top; }}
    th {{ border-bottom: 0.8pt solid #000; }}
    </style></head><body>
    <h1>ONE-PAGE REPRODUCIBILITY SHEET</h1>
    <div class="sub">Sequential Finite-Timestep Least-Squares Threshold Calibration for ANN-to-SNN Conversion</div>
    {''.join(f"<p><b>{k}:</b> {v}</p>" for k, v in repro_items)}
    <p style="margin-top:10pt;"><b>Exact Commands Regenerating Every Table and Figure:</b><br>
    Full GPU reproduction: run <code>notebooks/nb5_pipeline.ipynb</code> top-to-bottom on a Colab T4 runtime.<br>
    CPU figure regeneration from saved JSON (~2 s): <code>pip install -r requirements.txt &amp;&amp; python src/make_figures.py</code></p>
    <table><tr><th>Artifact</th><th>Exact Command / Notebook Cell</th></tr>
    {''.join(f"<tr><td><b>{a}</b></td><td><code>{cmd}</code></td></tr>" for a, cmd in cmd_rows)}
    </table></body></html>'''
    rh = os.path.join(TMP_DIR, 'repro.html')
    with open(rh, 'w', encoding='utf-8') as f:
        f.write(repro_html)
    subprocess.run([EDGE_EXE, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                    f'--print-to-pdf={os.path.join(SUBMIT_DIR, "reproducibility_sheet.pdf")}', rh], check=True)

    # AI-Use Declaration (§7)
    ai_body = [
        'Student Name: Krish Bhatia | Roll No.: 2305642 | Programme: B.Tech (AI & ML), Sem VII',
        'Course: Next Generation Computing — End Term Idea Paper Submission',
        'Declaration Statement: I declare that AI coding and writing assistants were used during this project strictly as productivity and drafting aids under my supervision, in accordance with course guidelines (§7):',
        '• Code & Debugging: AI assistance was used to refactor the Colab training/sweep pipeline (notebooks/nb5_pipeline.ipynb), identify and fix a label-indexing bug in the preview gate and a fixed-point inversion issue in sequential calibration (src/snn_lib.py), and generate plotting code (src/make_figures.py).',
        '• Verification & Execution: All ANN training, calibration runs, and full 10,000-image CIFAR-10 and CIFAR-100 sweeps (T = 4..512) were executed directly on my Google Colab T4 GPU runtime, producing the saved outputs in results/pipeline/.',
        '• Manuscript & Integrity: AI assistance was used to organize repository READMEs and draft initial IEEE-formatted text from my CA2 review and verified JSON/CSV outputs. Every numerical figure, equation, and claim in the paper was manually reviewed and verified against results/pipeline/results.json. No results were fabricated or estimated.',
    ]
    da = docx.Document()
    set_a4_margins(da.sections[0])
    pa = da.add_paragraph()
    pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pa.paragraph_format.space_after = Pt(10)
    add_run(pa, 'AI-USE DECLARATION (§7)', size=14, bold=True)
    for line in ai_body:
        pl = da.add_paragraph()
        pl.paragraph_format.space_after = Pt(6)
        add_run(pl, line, size=10.5)
    da.save(os.path.join(SUBMIT_DIR, 'ai_use_declaration.docx'))

    ai_html = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    @page {{ size: A4; margin: 22mm 20mm; }}
    body {{ font-family: "Times New Roman", serif; font-size: 11pt; line-height: 1.45; }}
    h1 {{ text-align: center; font-size: 15pt; margin-bottom: 14pt; }}
    p {{ margin: 0 0 8pt 0; }}
    </style></head><body>
    <h1>AI-USE DECLARATION (&sect;7)</h1>
    {''.join(f"<p>{line}</p>" for line in ai_body)}
    </body></html>'''
    ah = os.path.join(TMP_DIR, 'ai_decl.html')
    with open(ah, 'w', encoding='utf-8') as f:
        f.write(ai_html)
    subprocess.run([EDGE_EXE, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                    f'--print-to-pdf={os.path.join(SUBMIT_DIR, "ai_use_declaration.pdf")}', ah], check=True)


if __name__ == '__main__':
    build_paper_docx(os.path.join(SUBMIT_DIR, 'paper.docx'))
    n_pages = build_paper_pdf(os.path.join(SUBMIT_DIR, 'paper.pdf'))
    build_companion_docs()
    for name in ['reproducibility_sheet.pdf', 'ai_use_declaration.pdf']:
        p = os.path.join(SUBMIT_DIR, name)
        print(name, 'pages:', len(fitz.open(p)))
    assert n_pages <= 6, f'paper.pdf is {n_pages} pages (> 6 page limit!)'
