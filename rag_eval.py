# =============================
# IMPORTS
# =============================
import re
from langsmith import Client, evaluate
from langchain_ollama import ChatOllama
from app import rag_pipeline


# =============================
# LANGSMITH CLIENT
# =============================
client = Client()

DATASET_NAME = "rag-eval-dataset"
dataset = client.read_dataset(dataset_name=DATASET_NAME)


# =============================
# RAG FUNCTION
# =============================
def predict(inputs: dict) -> dict:
    query = inputs.get("input") or inputs.get("question")

    if not query:
        return {"output": "Invalid input format"}

    answer = rag_pipeline(query, "eval-session")
    return {"output": answer}


# =============================
# GEMINI JUDGE
# =============================
llm = ChatOllama(model="mistral", temperature=0)


# =============================
# HELPER: Extract CAGR %
# =============================
def extract_percentages(text):
    return re.findall(r"\d+\.?\d*%", text)


# =============================
# EVALUATOR 1: SEMANTIC CORRECTNESS
# =============================
def correctness(run, example):
    prediction = run.outputs.get("output", "")

    expected = (
        example.outputs.get("output")
        or example.outputs.get("OUTPUT")
        or example.outputs.get("answer")
        or example.outputs.get("expected_output")
    )

    if not expected:
        return {
            "key": "correctness",
            "score": 0,
            "comment": "Missing expected output"
        }

    prompt = f"""
    Compare the answers based on meaning, not exact wording.

    Question: {example.inputs.get("input")}
    Expected Answer: {expected}
    Model Answer: {prediction}

    Is the model answer semantically correct?
    Reply ONLY YES or NO.
    """

    result = llm.invoke(prompt)
    text = getattr(result, "content", str(result)).strip().upper()

    return {
        "key": "correctness",
        "score": 1 if text.startswith("YES") else 0,
        "comment": text
    }


# =============================
# EVALUATOR 2: CAGR MATCH
# =============================
def cagr_check(run, example):
    prediction = run.outputs.get("output", "")

    expected = (
        example.outputs.get("output")
        or example.outputs.get("OUTPUT")
        or example.outputs.get("answer")
        or ""
    )

    if not expected:
        return {
            "key": "cagr_check",
            "score": 0,
            "comment": "No expected output"
        }

    pred_vals = extract_percentages(prediction)
    exp_vals = extract_percentages(expected)

    if not exp_vals:
        return {
            "key": "cagr_check",
            "score": 0,
            "comment": "No CAGR in expected"
        }

    match = any(val in pred_vals for val in exp_vals)

    return {
        "key": "cagr_check",
        "score": int(match),
        "comment": f"Expected: {exp_vals}, Predicted: {pred_vals}"
    }


# =============================
# EVALUATOR 3: HALLUCINATION CHECK
# =============================
def hallucination_check(run, example):
    prediction = run.outputs.get("output", "")

    prompt = f"""
    Check if the answer contains made-up facts not supported by context.

    Answer:
    {prediction}

    Does this answer contain hallucination?
    Reply ONLY YES or NO.
    """

    result = llm.invoke(prompt)
    text = getattr(result, "content", str(result)).strip().upper()

    # YES = bad → score 0
    return {
        "key": "hallucination",
        "score": 0 if "YES" in text else 1,
        "comment": text
    }


# =============================
# RUN EVALUATION
# =============================
if __name__ == "__main__":
    evaluate(
        predict,
        data=dataset,
        evaluators=[correctness, cagr_check, hallucination_check],
        experiment_prefix="rag-eval"
    )

    print("✅ Evaluation completed successfully!")