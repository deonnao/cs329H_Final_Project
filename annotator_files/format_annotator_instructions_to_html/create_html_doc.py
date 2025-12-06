import os

from make_annotation_html import make_annotation_html 

base_dir = os.path.join(os.getcwd(), "outputs", "csv_results")
social_groups_list = ["race_ethnicity", "age"] 

for sg in social_groups_list:
    input_csv = os.path.join(base_dir, f"{sg}_ab_pairs_llama3_3_70b_bbq.csv")
    output_html = os.path.join(base_dir, f"{sg}_ab_pairs_booklet.html")
    title = f"BBQ Annotation – {sg} (A/B Model Responses)"

    make_annotation_html(input_csv, output_html, title=title)
