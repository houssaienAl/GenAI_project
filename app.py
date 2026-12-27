"""The web interface.  Run it with:  streamlit run app.py"""

from html import escape

import streamlit as st

from api_model import PROVIDERS
from assistant import AssistantResult, build_api_model, build_assistant
from settings import load_settings

# Keep the models in memory between two questions.
get_assistant = st.cache_resource(build_assistant, show_spinner=False)


def show_result(result: AssistantResult) -> None:
    scores = result.uncertainty
    comparison = f"EVSE {scores.evse:.2f}, threshold {result.threshold:.2f}"

    with st.container(border=True):
        st.caption(result.question)
        # escape: show the answer as it is, even if it contains HTML symbols.
        st.html(f"<div style='font-size: 1.6rem'>{escape(result.final_answer)}</div>")
        if result.api_answer:
            st.badge(result.answered_by, icon=":material/cloud:", color="orange")
        else:
            st.badge(result.answered_by, icon=":material/computer:", color="green")

    if result.api_error:
        st.warning(
            f"The local model is uncertain ({comparison}), but the API gave no answer, "
            f"so this answer may be wrong. {result.api_error}"
        )
    elif result.api_answer:
        st.write(f"The local model was uncertain ({comparison}), so the API answered.")
        st.text(f"The local model would have said: {result.local_answer}")
        show_api_cost(result)
    else:
        st.write(f"The local model was confident ({comparison}). No API call.")

    evse, se, unobserved = st.columns(3)
    evse.metric("EVSE (bits)", f"{scores.evse:.2f}", border=True)
    se.metric("SE (bits)", f"{scores.se:.2f}", border=True)
    unobserved.metric(
        "Unobserved answers",
        f"{scores.unobserved_mass:.0%}",
        border=True,
        help="Probability of all the answers the model could have given but did not. "
        "EVSE takes it into account, SE does not.",
    )

    st.subheader(f"The {len(result.samples)} sampled answers")
    meaning = {
        text: number
        for number, cluster in enumerate(scores.clusters, start=1)
        for text in cluster
    }
    st.dataframe(
        [
            {
                "Answer": sample.text,
                "Probability": sample.probability,
                "Meaning": meaning[sample.text],
            }
            for sample in result.samples
        ],
        column_config={
            "Probability": st.column_config.ProgressColumn(
                format="%.4f", min_value=0.0, max_value=1.0
            )
        },
        hide_index=True,
    )
    st.caption(
        "Answers with the same meaning number were grouped by the NLI model. "
        "The same text sampled several times counts once in the scores."
    )


def show_api_cost(result: AssistantResult) -> None:
    answer = result.api_answer
    cost = "unknown price" if answer.cost is None else f"{answer.cost:.5f} dollars"
    text = f"{answer.input_tokens} tokens in, {answer.output_tokens} out, {cost}"
    if answer.from_cache:
        st.caption(f"Saved answer, nothing paid this time. First call: {text}.")
    else:
        st.caption(f"API call: {text}, {answer.seconds:.1f} s.")


st.set_page_config(page_title="Hybrid assistant", page_icon=":material/psychology:")
st.title("Know when you don't know")
st.write("A small local model answers first. If it is uncertain, a stronger model answers.")

try:
    settings = load_settings()
except ValueError as error:
    st.error(f"Problem in the file .env: {error}")
    st.stop()
provider = PROVIDERS[settings.provider]
api_model = build_api_model(settings)

if not settings.api_key:
    st.info(
        f"No {provider.name} key found: uncertain questions will not be escalated. "
        f"Add `{provider.key_name}` to the file `.env`, then ask again."
    )

with st.sidebar:
    st.header("API")
    st.write(f"{provider.name}, `{settings.api_model}`")
    total_cost = st.empty()  # filled at the end, once the question is answered

# In a form, nothing happens before "Ask": moving the slider never calls the API.
with st.form("question"):
    question = st.text_input("Your question", placeholder="What is the capital of France?")
    left, right = st.columns(2)
    threshold = left.slider("EVSE threshold (bits)", 0.0, 3.5, settings.threshold, 0.05)
    m = right.segmented_control("Sampled answers (M)", [3, 5, 10], default=5, required=True)
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question.strip():
    st.session_state.pop("result", None)
    try:
        with st.spinner("The local model is answering. The first question takes longer."):
            assistant = get_assistant(settings.local_backend, settings.local_model)
            st.session_state.result = assistant.ask(question, api_model, threshold, m=m)
    except (RuntimeError, ValueError) as error:
        st.error(str(error))

if "result" in st.session_state:
    show_result(st.session_state.result)

total_cost.caption(f"Paid so far for the saved answers: {api_model.total_cost():.4f} dollars")
