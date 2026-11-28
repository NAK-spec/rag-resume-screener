"""Streamlit UI in an ATS shell.

Three pages: Screen (configure a run and launch it), Candidates (ranked rows with a
per-candidate evidence drawer), Study config (the retrieval/model/runtime constants and
the artifacts behind each headline number).

Every number shown here comes either from the run that just happened or from a committed
artifact named next to it. There are no mock values in this file by design - a card that
would need invented data is a card that does not get built.
"""
import csv
import io
import statistics
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd
import streamlit as st

from rag import auth
from rag.config import (CHUNK_OVERLAP, CHUNK_WORDS, EMBED_MODEL, MAX_EVIDENCE_WORDS,
                        MODELS, N_THREADS, RAG_EVIDENCE_FRACTION,
                        RAG_MIN_EVIDENCE_WORDS, SIM_FLOOR, TOP_K)
from rag.index import ResumeIndex, embedder_for
from rag.ingest import chunk_text, clean, extract_text, split_requirements
from rag.llm import (KEYWORD_MATCH_FRACTION, KeywordCoverageLLM, RetrievalOnlyLLM,
                     document_terms, keyword_coverage, load_llm)
from rag.screen import screen_resume

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
NO_LLM_CHOICES = ["Keyword coverage (no LLM)", "Retrieval-only (no LLM)"]
MODEL_CHOICES = list(MODELS.keys()) + NO_LLM_CHOICES
RESUME_TYPES = {"txt", "pdf", "docx"}
# Keyword coverage is the default: it loads no model, and it agreed better with the
# sample labels than retrieval-only scoring (see keyword_coverage_eval.log).
DEFAULT_MODEL = MODEL_CHOICES.index("Keyword coverage (no LLM)")

THEME = """
<style>
[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
h1, h2, h3 { letter-spacing: -0.015em; }
[data-testid="stVerticalBlockBorderWrapper"] {
  box-shadow: 0 2px 8px rgba(0, 0, 0, .35);
}
.hl-brand {
  width: 54px; height: 54px; border-radius: 14px;
  background: #34A98A; color: #08110D;
  display: flex; align-items: center; justify-content: center;
  font-weight: 700; font-size: 1.02rem; letter-spacing: .1em;
  margin-bottom: 18px;
}
.hl-kicker {
  color: #7E8C99; font-size: .82rem; letter-spacing: .09em;
  text-transform: uppercase; margin-bottom: 6px;
}
</style>
"""

st.set_page_config(page_title="Resume Screener", layout="wide")
st.markdown(THEME, unsafe_allow_html=True)


def chips(pairs):
    """Header metadata as inline-code tags - the ATS idiom, styled by the theme tokens."""
    return " · ".join(f"`{k} {v}`" for k, v in pairs)


def req_chips(reqs):
    return " · ".join(f"`[{i}]` {r}" for i, r in enumerate(reqs, 1))


@st.cache_data(show_spinner=False)
def load_sample():
    """The study corpus: the CVs in data/resumes plus the human rubric score for each."""
    labels = {}
    if (DATA_DIR / "labels.csv").exists():
        with (DATA_DIR / "labels.csv").open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                labels[row["resume_id"]] = int(row["human_score"])
    pairs = []
    for f in sorted((DATA_DIR / "resumes").glob("*")):
        if f.suffix.lower() in {".txt", ".pdf", ".docx"}:
            pairs.append((f.name, clean(extract_text(f.name, f.read_bytes()))))
    return labels, pairs


def default_jd():
    p = DATA_DIR / "job_description.txt"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def unique_name(name, seen):
    """Two CVs called CV.txt would share one resume id, and retrieval filters chunks by
    resume id - so a collision would let one candidate answer for the other."""
    if name not in seen:
        seen.add(name)
        return name
    stem, dot, ext = name.rpartition(".")
    i = 2
    while f"{stem}_{i}{dot}{ext}" in seen:
        i += 1
    name = f"{stem}_{i}{dot}{ext}"
    seen.add(name)
    return name


def expand_uploads(files):
    """[(resume_id, text)] from the uploaded files, unpacking any ZIP.

    Archive members are read out of memory and never written to disk, and only a
    member's basename is ever used, so a '../' entry name in someone else's ZIP
    cannot place a file anywhere.
    """
    out, seen, skipped, empty = [], set(), [], []
    for f in files:
        data = f.read()
        members = []
        if Path(f.name).suffix.lower() == ".zip":
            try:
                zf = zipfile.ZipFile(io.BytesIO(data))
            except zipfile.BadZipFile:
                st.error(f"`{f.name}` is not a readable ZIP archive.")
                continue
            with zf:
                for m in zf.infolist():
                    parts = PurePosixPath(m.filename).parts
                    base = parts[-1] if parts else ""
                    if m.filename.endswith("/") or not base or base.startswith("."):
                        continue
                    if base == "__MACOSX" or ".." in parts:
                        continue
                    if Path(base).suffix.lstrip(".").lower() not in RESUME_TYPES:
                        skipped.append(base)
                        continue
                    members.append((base, zf.read(m)))
        elif Path(f.name).suffix.lstrip(".").lower() in RESUME_TYPES:
            members.append((f.name, data))
        else:
            skipped.append(f.name)
            continue
        for base, blob in members:
            text = clean(extract_text(base, blob))
            if not text.split():
                empty.append(base)
                continue
            out.append((unique_name(base, seen), text))
    if skipped:
        st.caption(f"Ignored {len(skipped)} unsupported file(s): "
                   + ", ".join(f"`{s}`" for s in skipped[:6])
                   + (" ..." if len(skipped) > 6 else ""))
    if empty:
        st.warning(f"{len(empty)} file(s) yielded no text - a scanned PDF has no text "
                   "layer to retrieve from: " + ", ".join(f"`{e}`" for e in empty[:6]))
    return out


def n_evidenced(result) -> int:
    return sum(1 for refs in result.evidence_refs.values() if refs)


# What a small model writes when it means "nothing in this list".
EMPTY_ITEMS = {"", "none", "n/a", "na", "nil", "null"}


def tidy_lists(result, reqs):
    """Drop placeholder items such as "none", and put any requirement the answer left out
    of both lists under missing, so that none silently disappears."""
    def real(items):
        return [x for x in items
                if str(x).strip().strip(".[]()").lower() not in EMPTY_ITEMS]

    result.matched = real(result.matched)
    result.missing = real(result.missing)
    result.missing += [r for r in reqs
                       if r not in result.matched and r not in result.missing]


def split_matched(result, run):
    """(matched, please verify). A match goes to "please verify" when the requirement's
    key words are not in the CV. The keyword scorer already applies that test."""
    if run["variant"] == "Keyword coverage (no LLM)":
        return list(result.matched), []
    terms = run["doc_terms"][result.resume_id]
    found, verify = [], []
    for item in result.matched:
        ok = keyword_coverage(str(item), terms)[0] >= KEYWORD_MATCH_FRACTION
        (found if ok else verify).append(item)
    return found, verify


def ranked_rows(results, hide_names):
    """[(rank, shown name, result)] for results sorted best first. Equal scores share a
    rank (1, 1, 3), and hidden names become Candidate 001, 002 and so on."""
    rows, rank, previous = [], 0, None
    for position, r in enumerate(results, 1):
        if r.score != previous:
            rank, previous = position, r.score
        name = f"Candidate {position:03d}" if hide_names else r.resume_id
        rows.append((rank, name, r))
    return rows


def spreadsheet_safe(text):
    """A cell starting with = + - or @ would run as a formula when the CSV is opened."""
    return f"'{text}" if text.startswith(("=", "+", "-", "@")) else text


def ranking_csv(rows, run):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Rank", "Candidate", "Match score", "Matched", "Please verify",
                     "Not found, please check"])
    for rank, name, r in rows:
        matched, verify = split_matched(r, run)
        writer.writerow([rank, spreadsheet_safe(name), r.score,
                         spreadsheet_safe("; ".join(matched)),
                         spreadsheet_safe("; ".join(verify)),
                         spreadsheet_safe("; ".join(r.missing))])
    # utf-8-sig so Excel reads accented names correctly
    return out.getvalue().encode("utf-8-sig")


auth.init_db()
if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is None:
    _, mid, _ = st.columns([1, 1.15, 1])
    with mid:
        st.markdown('<div class="hl-kicker">Private resume screening</div>'
                    '<div class="hl-brand">RS</div>', unsafe_allow_html=True)
        st.title("Resume Screener")
        st.caption("Sign in to screen candidates.")
        with st.container(border=True):
            tab_login, tab_signup = st.tabs(["Log in", "Sign up"])
            with tab_login:
                with st.form("login_form"):
                    u = st.text_input("Username")
                    p = st.text_input("Password", type="password")
                    if st.form_submit_button("Log in", type="primary"):
                        name = auth.verify_user(u, p)
                        if name:
                            st.session_state.user = name
                            st.rerun()
                        else:
                            st.error("Wrong username or password.")
            with tab_signup:
                with st.form("signup_form"):
                    u2 = st.text_input("Choose a username")
                    p2 = st.text_input("Choose a password (8+ characters)", type="password")
                    p3 = st.text_input("Repeat password", type="password")
                    if st.form_submit_button("Create account", type="primary"):
                        if p2 != p3:
                            st.error("Passwords do not match.")
                        else:
                            ok, msg = auth.create_user(u2, p2)
                            if ok:
                                # Signing in here instead of asking for the password again
                                # avoids the one place a browser autofill can make a new
                                # account look lost.
                                st.session_state.user = u2.strip()
                                st.rerun()
                            else:
                                st.error(msg)
    st.stop()


@st.cache_resource(show_spinner="Loading model...")
def get_llm(variant: str):
    if variant == "Keyword coverage (no LLM)":
        return KeywordCoverageLLM()
    if variant == "Retrieval-only (no LLM)":
        return RetrievalOnlyLLM()
    return load_llm(MODELS[variant])


@st.cache_resource(show_spinner="Loading embedder...")
def get_embedder(prefer_dense: bool):
    # embedder_for, not Embedder: a dense load that silently fell back to TF-IDF would
    # score evidence against the wrong similarity scale and the floor would be mis-tuned.
    return embedder_for("dense" if prefer_dense else "tfidf")


def run_screening(pairs, jd, mode, top_k, variant, kind):
    try:
        embedder = get_embedder(kind == "dense")
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
    index = ResumeIndex(embedder)
    chunks = [c for rid, t in pairs for c in chunk_text(rid, t)]
    index.build(chunks, extra_corpus=[jd])
    llm = get_llm(variant)
    if variant in MODELS and isinstance(llm, RetrievalOnlyLLM):
        st.warning(f"Model file for '{variant}' not found in ./models - using "
                   "retrieval-only scoring. See README to download it.")
    reqs = split_requirements(jd) or [jd]
    sample_labels, _ = load_sample()

    bar = st.progress(0.0, text=f"Screening {len(pairs)} candidates...")
    results = []
    for i, (rid, txt) in enumerate(pairs):
        results.append(screen_resume(rid, jd, index, llm, mode=mode,
                                     full_text=txt, top_k=top_k))
        bar.progress((i + 1) / len(pairs), text=f"Screening {i + 1} of {len(pairs)}")
    bar.empty()
    for result in results:
        tidy_lists(result, reqs)
    results.sort(key=lambda r: -r.score)
    st.session_state["run"] = {
        "results": results, "reqs": reqs, "mode": mode, "top_k": top_k,
        "variant": variant, "kind": kind, "floor": SIM_FLOOR.get(index.embedder.kind, 0.0),
        "n_chunks": len(chunks),
        "doc_terms": {rid: document_terms(txt) for rid, txt in pairs},
        "labels": {rid: sample_labels[rid] for rid, _ in pairs if rid in sample_labels},
    }


@st.dialog("Candidate", width="large")
def candidate_detail(result, cfg, name, hide_names, technical):
    reqs, labels, mode = cfg["reqs"], cfg["labels"], cfg["mode"]
    keyword = cfg["variant"] == "Keyword coverage (no LLM)"
    st.markdown(f"### {name}")
    st.metric("Match score", f"{result.score}/100",
              help="How well this CV matched the job requirements. Please check the CV "
                   "before making a decision.")

    matched, verify = split_matched(result, cfg)
    if verify:
        st.warning("**Please verify before relying on this result.** The key words for "
                   "these requirements were not found in the CV, although they were "
                   "marked as matched. The score and explanation may be wrong too.\n\n"
                   + "\n".join(f"- {x}" for x in verify))

    if keyword:
        absent = result.rationale.partition("Absent words:")[2].strip().rstrip(".")
        if absent and absent != "none":
            st.markdown(f"**Words not found in the CV:** {absent}")
        st.caption("This check looks for words. A candidate may describe a skill in "
                   "different words, so please check the CV.")
    elif hide_names:
        st.caption("The written explanation is hidden while names are hidden, because "
                   "it may mention the candidate.")
    else:
        st.markdown(f"**Explanation**  \n{result.rationale or '_none given_'}")
    m1, m2 = st.columns(2)
    m1.markdown("**Matched**")
    m1.markdown("\n".join(f"- {x}" for x in matched) or "- _none_")
    m2.markdown("**Not found, please check**")
    m2.markdown("\n".join(f"- {x}" for x in result.missing) or "- _none_")

    if not technical:
        return
    st.divider()
    st.caption(chips([("mode", mode), ("retriever", cfg["kind"]),
                      ("floor", cfg["floor"]), ("top-k", cfg["top_k"]),
                      ("prompt", f"{result.prompt_words} w")]))
    if result.resume_id in labels:
        st.metric("Reference score (samples only)", f"{labels[result.resume_id]}/100",
                  help="Made-up score for a sample CV, from data/labels.csv. Never shown "
                       "to the model.")

    if cfg["variant"] == "Keyword coverage (no LLM)":
        st.caption(f"This score came from whole-document keyword coverage: a requirement "
                   f"counts as matched when at least "
                   f"{int(KEYWORD_MATCH_FRACTION * 100)}% of its asks are words of the CV "
                   "(one ask per content word; a list of tools or degree names counts as "
                   "one). It does not read the passages below, and it does not change "
                   "with the retriever choice.")

    if hide_names:
        st.caption("CV passages are hidden while names are hidden.")
        return
    if mode == "full":
        st.caption("Full-context baseline: the whole resume was pasted into the prompt, so "
                   "there is no requirement-to-passage map to show. With the 4-bit model "
                   "this mode emitted 33/33 identical scores - it does not rank; in "
                   "Retrieval-only mode the heuristic still varies the score.")
        return
    if not result.evidence_refs:
        st.caption("No retrieval map was recorded for this run.")
        return

    matched_set = set(result.matched)
    rows, evidenced, over = [], 0, 0
    for i, req in enumerate(reqs, 1):
        refs = result.evidence_refs.get(req, [])
        claimed = req in matched_set
        if refs:
            evidenced += 1
        elif claimed:
            over += 1
        rows.append({"#": i, "Requirement": req, "Passages": ", ".join(refs) or "—",
                     "The prompt printed": "evidence" if refs else "none",
                     "Claimed matched": "yes" if claimed else "no"})
    st.markdown("**What the model was shown**")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                 column_config={
                     "#": st.column_config.NumberColumn(width="small"),
                     "Requirement": st.column_config.TextColumn(width="large"),
                     "The prompt printed": st.column_config.TextColumn(
                         help="'none' means the requirement reached the prompt with no "
                              "supporting passage - the [i] none line the retrieval floor "
                              "exists to make honest."),
                 })
    st.caption(f"{evidenced} of {len(rows)} requirements arrived with a passage; the prompt "
               f"printed `none` for the rest. The answer lists {len(matched_set)} "
               "requirements as matched.")
    if over:
        st.warning(f"{over} requirements the model called matched had no passage of their "
                   "own in its prompt. That is the over-claim the study measures (24 of 30 "
                   "CVs in the RAG condition) - a finding about the instruction follower, "
                   "not evidence about this candidate.")
    snips = list(dict.fromkeys(s for block in result.evidence.values() for s in block))
    if snips:
        with st.expander(f"The {len(snips)} passages pasted into the prompt"):
            for s in snips:
                st.markdown(f"> {s}")


def page_screen():
    st.title("Screen")
    st.caption("Compare CVs with the job requirements. A person makes the final decision.")

    with st.expander("Advanced settings"):
        c1, c2, c3, c4 = st.columns([1.15, 1.6, .75, 1.3])
        variant = c1.selectbox("Model / quantization", MODEL_CHOICES, index=DEFAULT_MODEL,
                               key="variant",
                               help="Only Q4_K_M is present on this machine, and only "
                                    "Q4_K_M was benchmarked - one point on the "
                                    "quantization curve. The two no-LLM rows are "
                                    "different scorers, not cheaper models: chunk "
                                    "similarity reads the retrieval score, keyword "
                                    "coverage reads the document. Both are priced in "
                                    "keyword_coverage_eval.log.")
        mode = c2.segmented_control("Context strategy", ["rag", "full"], default="rag",
                                    key="mode",
                                    format_func=lambda m: "RAG (retrieved evidence)"
                                    if m == "rag" else "Full resume (baseline)") or "rag"
        top_k = c3.slider("Chunks per requirement", 1, 8, TOP_K, key="top_k")
        kind = c4.pills("Retriever", ["tfidf", "dense"], default="tfidf", key="kind",
                        format_func=lambda e: "TF-IDF (study headline)" if e == "tfidf"
                        else "Dense (MiniLM)") or "tfidf"

    with st.container(border=True):
        st.subheader("Job and applicants")
        jd = st.text_area("Job description (one requirement per line works best)",
                          value=default_jd(), height=170, key="jd")
        reqs = split_requirements(jd)
        if reqs:
            st.markdown(req_chips(reqs))
            st.caption(f"{len(reqs)} requirements found. A job title on its own does not "
                       "count as one.")
        else:
            st.caption("No requirements found yet. Write one per line.")
        source = st.radio("Candidate source",
                          ["Try sample CVs", "Upload my own"], key="source")
        pairs = []
        if source.startswith("Try"):
            _, pairs = load_sample()
            st.caption(f"{len(pairs)} sample CVs.")
        else:
            files = st.file_uploader("Resumes (.pdf, .docx, .txt - or a .zip of them)",
                                     type=["pdf", "docx", "txt", "zip"],
                                     accept_multiple_files=True, key="uploads")
            pairs = expand_uploads(files)
            if pairs:
                st.caption(f"{len(pairs)} candidate file(s) read.")

        if st.button("Screen candidates", type="primary",
                     disabled=not (reqs and pairs)):
            run_screening(pairs, jd.strip(), mode, top_k, variant, kind)
            st.switch_page(PAGE_CANDIDATES)

    with st.container(border=True):
        st.subheader("Last run")
        run = st.session_state.get("run")
        if not run:
            st.info("Nothing has been screened in this session yet.")
            return
        res, reqs = run["results"], run["reqs"]
        scores = [r.score for r in res]
        m1, m2 = st.columns(2)
        m1.metric("Candidates", len(res))
        m2.metric("Average score", f"{statistics.mean(scores):.1f}/100")
        if st.session_state.get("technical"):
            m3, m4 = st.columns(2)
            m3.metric("Requirements with evidence",
                      f"{statistics.mean([n_evidenced(r) for r in res]):.1f} / {len(reqs)}",
                      help="Average number of requirements that reached the prompt with "
                           "at least one passage. The retrieval floor exists to keep this "
                           "honest.")
            m4.metric("Mean latency",
                      f"{statistics.mean([r.latency_s for r in res]):.1f} s",
                      help="From this 4-thread CPU laptop, end-to-end with prefill, so "
                           "lower than decode-only numbers llama.cpp reports.")
            st.caption(chips([("model", run["variant"]), ("mode", run["mode"]),
                              ("retriever", run["kind"]), ("floor", run["floor"]),
                              ("top-k", run["top_k"]), ("chunks", run["n_chunks"])]))
        st.page_link(PAGE_CANDIDATES, label="Open the ranking",
                     icon=":material/groups:")


def page_candidates():
    run = st.session_state.get("run")
    st.title("Candidates")
    if not run or "doc_terms" not in run:
        st.info("Nothing has been screened in this session yet.")
        st.page_link(PAGE_SCREEN, label="Go to the screening form",
                     icon=":material/search:")
        return
    res = run["results"]
    technical = st.session_state.get("technical", False)
    if technical:
        st.caption(chips([("mode", run["mode"]), ("retriever", run["kind"]),
                          ("top-k", run["top_k"]), ("model", run["variant"]),
                          ("n", len(res))]))

    f1, f2 = st.columns([2, 1])
    query = f1.text_input("Search candidates", key="search").strip().lower()
    show = f2.selectbox("Show", ["Top 10", "Top 20", "All"], key="show")
    hide_names = st.toggle("Hide names", key="hide_names")
    rows = ranked_rows(res, hide_names)
    if query:
        shown = [row for row in rows if query in row[1].lower()]
    elif show == "All":
        shown = rows
    else:
        limit = int(show.split()[1])
        shown = [row for row in rows if row[0] <= limit]
    st.download_button("Download full ranking (CSV)", data=ranking_csv(rows, run),
                       file_name="ranking.csv", mime="text/csv",
                       icon=":material/download:")

    with st.container(border=True):
        st.subheader("Ranking")
        st.caption(f"Showing {len(shown)} of {len(rows)} candidates. "
                   + ("Search looks through all candidates. " if query else "")
                   + "Equal scores share the same rank.")
        for rank, name, r in shown:
            c1, c2, c3, c4 = st.columns([.4, 2.6, 2, .8])
            c1.markdown(f"**{rank}**")
            matched, verify = split_matched(r, run)
            sub = f"{len(matched)} matched · {len(r.missing)} to check"
            if verify:
                sub += f" · ⚠️ {len(verify)} to verify"
            if technical:
                if r.evidence_refs and run["variant"] != "Keyword coverage (no LLM)":
                    none_ct = sum(1 for refs in r.evidence_refs.values() if not refs)
                    sub += f" · {none_ct} reqs had no passage"
                sub += f" · prompt {r.prompt_words} w · {r.latency_s:.2f} s"
                if r.resume_id in run["labels"]:
                    sub += f" · reference score {run['labels'][r.resume_id]}"
            c2.markdown(f"**{name}**  \n{sub}")
            c3.progress(r.score / 100, text=f"{r.score}/100")
            if c4.button("Open", key=f"open_{r.resume_id}"):
                candidate_detail(r, run, name, hide_names, technical)
    st.info("Scores support, not replace, human review. This tool has not been shown to "
            "be free of bias.")


def page_study_config():
    st.title("Study config")
    st.caption("The constants a run actually uses, and where each headline number comes "
               "from. Read-only.")

    with st.container(border=True):
        st.subheader("Retrieval")
        c1, c2, c3 = st.columns(3)
        c1.metric("Chunking", f"{CHUNK_WORDS}/{CHUNK_OVERLAP}",
                  help="words per chunk / overlapping words. The geometry sweep prices "
                       "45/10 at +0.184 score ceiling for +13.1% prompt - priced, and not "
                       "yet scored with a model.")
        c2.metric("Default top-k", TOP_K)
        c3.metric("Evidence budget", f"{MAX_EVIDENCE_WORDS} w cap",
                  help=f"min({MAX_EVIDENCE_WORDS}, document, max({RAG_MIN_EVIDENCE_WORDS}, "
                       f"{RAG_EVIDENCE_FRACTION} x document)) - a budget that must fill is "
                       "a budget that fabricates.")
        st.dataframe(pd.DataFrame([
            {"Embedder": "tfidf", "Floor": SIM_FLOOR["tfidf"],
             "Strong-weak gap at peak": 2.75, "Swept in": "sweep_tfidf_v2.log"},
            {"Embedder": "dense (MiniLM)", "Floor": SIM_FLOOR["dense"],
             "Strong-weak gap at peak": 2.31, "Swept in": "sweep_dense_fine_v2.log"},
        ]), width="stretch", hide_index=True)
        st.caption(f"Dense embedder weights: `{EMBED_MODEL}`. Gap = requirements left with "
                   "evidence, strong candidate minus weak candidate, at that floor.")

    with st.container(border=True):
        st.subheader("Model files")
        rows = []
        for name, path in MODELS.items():
            present = path.exists()
            rows.append({"Variant": name, "File": path.name,
                         "On disk": "yes" if present else "no",
                         "Size (MB)": round(path.stat().st_size / 1e6, 1) if present else 0,
                         "Benchmarked here": "yes" if name == "Q4_K_M (4-bit)" else "no"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("One quantization level measured end-to-end: a point on the curve, not "
                   "the curve.")

    with st.container(border=True):
        st.subheader("Runtime")
        r1, r2, r3 = st.columns(3)
        r1.metric("Inference threads", N_THREADS)
        r2.metric("Context / max new tokens", "4096 / 220")
        r3.metric("Hardware", "CPU only",
                  help="4-thread laptop. Latency will not transfer; compare avg_latency_s, "
                       "not avg_tok_per_s.")

    with st.container(border=True):
        st.subheader("Provenance")
        for f, note in [
            ("results_v2.csv", "headline tfidf run: rho 0.753 against the rubric labels"),
            ("results_v2_repeat.csv", "second process: 0 of 66 rows differ from the first"),
            ("significance.log", "permutation p, bootstrap CI, paired tests"),
            ("power_analysis.log", "what n = 33 could have detected: MDE ~0.46, and 15.1% "
                                   "power on the embedder comparison"),
            ("retrieval_quality.log", "what the retriever delivers, and the 0.864 score "
                                      "granularity ceiling"),
            ("geometry_sweep.log", "the chunk/budget/top-k/floor frontier, measured with no "
                                   "model"),
            ("keyword_coverage_eval.log", "the two no-LLM scorers measured against the same "
                                          "labels: rho 0.306 chunk similarity, 0.787 keyword "
                                          "coverage"),
            ("planning_eval.log", "the same budget spent by a forward search instead of by "
                                  "ranking: 0.717 → 0.752 shipped, 0.789 at 2x, beam width "
                                  "worth nothing at this budget"),
            ("trained_eval.log", "ridge screener and passage-value model fitted on the 33 "
                                 "labels, leave-one-out: MAE 14.06 vs the rule's 22.45 at rho "
                                 "0.771 vs 0.787"),
            ("bias_q4.log", "identity-vs-placebo audit: no effect separable, n_effective = 1"),
            ("ARTIFACTS.md", "index of every committed measurement - read it before quoting "
                             "any results_*.csv; three configurations disagree"),
        ]:
            st.markdown(f"- `{f}` — {note}" if (ROOT / f).exists()
                        else f"- `{f}` — not in this checkout")
        st.caption("Every number on this page comes from a committed artifact or from "
                   "rag/config.py. Nothing here is a mock value.")


with st.sidebar:
    st.write(f"Signed in as **{st.session_state.user}**")
    if st.button("Log out"):
        st.session_state.user = None
        st.rerun()
    st.toggle("Show technical details", key="technical",
              help="Extra measurements and the Study config page, for the research study.")

PAGE_SCREEN = st.Page(page_screen, title="Screen", icon=":material/search:",
                      default=True)
PAGE_CANDIDATES = st.Page(page_candidates, title="Candidates", icon=":material/groups:")
PAGE_STUDY_CONFIG = st.Page(page_study_config, title="Study config",
                            icon=":material/settings:")

pages = [PAGE_SCREEN, PAGE_CANDIDATES]
if st.session_state.get("technical"):
    pages.append(PAGE_STUDY_CONFIG)
nav = st.navigation(pages)
nav.run()