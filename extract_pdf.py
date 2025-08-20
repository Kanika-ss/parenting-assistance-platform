import os
import json
from pdfminer.high_level import extract_text
import re

# Directory containing your PDFs
pdf_dir = r'/pdf_files'

# Directory to save extracted text
text_dir = r'/Extracted_Texts'

# Directory to save JSONL file
jsonl_file = r'/data_set.jsonl'

os.makedirs(text_dir, exist_ok=True)

def extract_label_prompt_response(text):
    """
    This function will process the extracted text and separate labels, prompts, and responses.
    You can adjust the regex to fit the format of your extracted text.
    """
    # Example regex patterns for matching labels, questions, and answers
    label_pattern = r"([A-Za-z ]+):"  # Simple label matching, adjust if necessary
    question_answer_pattern = r"([0-9]+\..*?)(?=\n[0-9]+\.)"  # Pattern for question blocks

    # Find labels
    labels = re.findall(label_pattern, text)
    
    # Find questions and answers (You can adjust this as needed based on the text format)
    question_answer_pairs = re.findall(question_answer_pattern, text, flags=re.DOTALL)
    
    data = []
    
    # For each label, process corresponding questions and answers
    for label in labels:
        for qa in question_answer_pairs:
            questions_answers = qa.strip().split('\n')  # Assuming each QA block has the question and answer on separate lines
            if len(questions_answers) > 1:
                question = questions_answers[0].strip()  # The question (prompt)
                answer = questions_answers[1].strip()  # The answer (response)
                data.append({
                    'label': label,
                    'prompt': question,
                    'response': answer
                })
    
    return data

def process_pdfs(pdf_dir, text_dir, jsonl_file):
    # Open the JSONL file to write the structured data
    with open(jsonl_file, 'w', encoding='utf-8') as jsonl_out:
        for pdf_file in os.listdir(pdf_dir):
            if pdf_file.endswith('.pdf'):
                pdf_path = os.path.join(pdf_dir, pdf_file)
                text = extract_text(pdf_path)
                
                # Extract label, prompt, response
                data = extract_label_prompt_response(text)
                
                # Write each entry as a line in the JSONL file
                for entry in data:
                    jsonl_out.write(json.dumps(entry, ensure_ascii=False) + '\n')
                
                print(f'Processed {pdf_file} and saved data to {jsonl_file}')

# Run the process
process_pdfs(pdf_dir, text_dir, jsonl_file)
