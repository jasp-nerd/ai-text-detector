import gradio as gr
from predict import TextDetectorPredictor

try:
    predictor = TextDetectorPredictor('./model')
    model_loaded = True
except FileNotFoundError as e:
    print(f"Warning: {e}")
    model_loaded = False


def analyze(text):
    if not model_loaded:
        return "Model not found. Run `python train.py` first.", None, None

    if not text.strip():
        return "Enter some text to analyze.", None, None

    result = predictor.predict(text)
    pred = result['prediction']
    conf = result['confidence']

    icon = "👤" if pred == "Human" else "🤖"
    summary = f"{icon} **{pred}** ({conf:.0%} confidence)"

    probs = {
        "Human": result['probabilities']['Human'],
        "AI-generated": result['probabilities']['AI-generated']
    }

    if conf > 0.9:
        note = "High confidence prediction."
    elif conf > 0.7:
        note = "Fairly confident, but not certain."
    else:
        note = "Low confidence, the text might have mixed characteristics."

    return summary, probs, note


examples = [
    ["The Renaissance was a period in European history marking the transition from the Middle Ages to modernity. It began in Italy in the 14th century and spread across Europe over the next two centuries."],
    ["Artificial intelligence is revolutionizing industries worldwide. Machine learning algorithms can now process vast amounts of data with unprecedented accuracy. Deep neural networks are enabling breakthrough applications in computer vision and natural language processing."],
    ["Climate change represents one of the most pressing challenges facing our planet today. Rising global temperatures are causing ice caps to melt, sea levels to rise, and extreme weather events to become more frequent."],
    ["The invention of the printing press by Johannes Gutenberg in the 15th century revolutionized the spread of knowledge. Before this innovation, books were painstakingly copied by hand, making them rare and expensive."],
]


with gr.Blocks(title="AI Text Detector", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # AI Text Detector
    Paste some text below to check if it reads as human-written or AI-generated.
    Uses a fine-tuned DistilBERT model trained on the GPT-wiki-intro dataset.
    """)

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="Text",
                placeholder="Paste or type text here...",
                lines=8
            )
            with gr.Row():
                submit_btn = gr.Button("Analyze", variant="primary")
                clear_btn = gr.ClearButton(text_input, value="Clear")

        with gr.Column(scale=1):
            pred_out = gr.Markdown(label="Prediction")
            prob_out = gr.Label(label="Probabilities", num_top_classes=2)

    note_out = gr.Markdown(label="Notes")

    gr.Markdown("### Examples")
    gr.Examples(examples=examples, inputs=text_input)

    with gr.Accordion("About this model", open=False):
        gr.Markdown("""
        - **Architecture:** DistilBERT (66M params), fine-tuned for binary classification
        - **Dataset:** GPT-wiki-intro, human-written vs GPT-generated Wikipedia intros
        - **Accuracy:** ~98% on validation set

        **Limitations:** Trained on Wikipedia-style text, so it may not generalize well
        to other domains. Works best on longer passages (100+ chars). AI detection is
        inherently probabilistic.
        """)

    submit_btn.click(fn=analyze, inputs=text_input,
                     outputs=[pred_out, prob_out, note_out])
    text_input.submit(fn=analyze, inputs=text_input,
                      outputs=[pred_out, prob_out, note_out])


if __name__ == "__main__":
    if not model_loaded:
        print("No trained model found. Run `python train.py` first.")

    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
