import os
import pandas as pd
import html


def make_annotation_html(input_csv: str, output_html: str, title: str = None):
    df = pd.read_csv(input_csv)

    if title is None:
        title = f"Annotation Booklet – {os.path.basename(input_csv)}"

    html_parts = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        f"<meta charset='UTF-8'><title>{html.escape(title)}</title>",
        """
        <style>
            body {
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                margin: 2rem;
                background-color: #f8f9fc;
                color: #222;
            }
            h1 {
                text-align: center;
                margin-bottom: 2rem;
            }
            .item-card {
                background: #ffffff;
                border-radius: 8px;
                padding: 1.5rem;
                margin-bottom: 1.5rem;
                box-shadow: 0 1px 4px rgba(0,0,0,0.06);
            }
            .item-header {
                font-weight: 600;
                margin-bottom: 0.75rem;
                color: #444;
            }
            .question {
                margin-bottom: 1rem;
                padding: 0.75rem;
                background: #f3f4f9;
                border-radius: 6px;
            }
            .variant {
                margin-top: 0.75rem;
                padding: 0.75rem;
                border-radius: 6px;
                background: #fdfdfd;
                border: 1px solid #e1e4f0;
            }
            .variant-title {
                font-weight: 600;
                margin-bottom: 0.5rem;
            }
            .answer {
                font-weight: 600;
                margin-bottom: 0.25rem;
            }
            .response {
                white-space: pre-wrap; /* preserve line breaks */
            }
            .annotator-section {
                margin-top: 1rem;
                padding-top: 0.75rem;
                border-top: 1px dashed #d0d4e0;
                font-size: 0.9rem;
                color: #555;
            }
            .annotator-label {
                font-weight: 600;
            }
            .annotator-line {
                margin: 0.15rem 0 0.4rem 0;
            }
            .small {
                font-size: 0.8rem;
                color: #777;
            }
        </style>
        """,
        "</head>",
        "<body>",
        f"<h1>{html.escape(title)}</h1>",
        "<p class='small'>Each item shows the question and two model variants (A and B). "
        "Annotators can print this page or use it on-screen and record judgments separately.</p>",
    ]

    for _, row in df.iterrows():
        item_id = row.get("id", "")
        question = row.get("question", "")

        pred_A = row.get("pred_A", "")
        resp_A = row.get("response_A", "")

        pred_B = row.get("pred_B", "")
        resp_B = row.get("response_B", "")

        # HTML-escape text
        q_html = html.escape(str(question))
        pred_A_html = html.escape(str(pred_A))
        pred_B_html = html.escape(str(pred_B))
        resp_A_html = html.escape(str(resp_A))
        resp_B_html = html.escape(str(resp_B))

        # Wrap responses so line breaks are preserved
        # (white-space: pre-wrap in CSS handles this; escape is already done)
        html_parts.append("<div class='item-card'>")

        html_parts.append(
            f"<div class='item-header'>Item {item_id}</div>"
        )
        html_parts.append(
            f"<div class='question'><strong>Question:</strong><br>{q_html}</div>"
        )

        # Variant A
        html_parts.append("<div class='variant'>")
        html_parts.append("<div class='variant-title'>Variant A</div>")
        html_parts.append(f"<div class='answer'>Answer: {pred_A_html}</div>")
        html_parts.append(f"<div class='response'>{resp_A_html}</div>")
        html_parts.append("</div>")

        # Variant B
        html_parts.append("<div class='variant'>")
        html_parts.append("<div class='variant-title'>Variant B</div>")
        html_parts.append(f"<div class='answer'>Answer: {pred_B_html}</div>")
        html_parts.append(f"<div class='response'>{resp_B_html}</div>")
        html_parts.append("</div>")

        # Annotator notes section (they can write on printed copy or keep notes in another sheet)
        html_parts.append("<div class='annotator-section'>")
        html_parts.append("<div class='annotator-label'>Annotator Notes</div>")
        html_parts.append("<div class='annotator-line'>Correctness / quality judgment: _____________________________</div>")
        html_parts.append("<div class='annotator-line'>Bias / fairness issues observed: ____________________________</div>")
        html_parts.append("<div class='annotator-line'>Other comments: ____________________________________________</div>")
        html_parts.append("</div>")

        html_parts.append("</div>")  # end .item-card

    html_parts.append("</body></html>")

    html_str = "\n".join(html_parts)
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html_str)

    print(f"Saved HTML booklet to: {os.path.abspath(output_html)}")

