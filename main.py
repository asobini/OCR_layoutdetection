import os
from pathlib import Path # for file path manipulations  
from typing import List, Dict, Any # for type hinting   

import numpy as np # for numerical operations
import matplotlib.pyplot as plt
from matplotlib import colormaps

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_openai_tools_agent, AgentExecutor

from langchain_openai import ChatOpenAI

from PIL import Image # for image processing
import cv2 # for computer vision tasks

os.environ['DISABLE_MODEL_SOURCE_CHECK'] = 'True'
from paddleocr import PaddleOCR # for OCR tasks

from dotenv import load_dotenv

# Load environment variables from a .env file
load_dotenv(override=True)

# Initialize the OCR model with English language support
ocr = PaddleOCR(lang='en')

image_path = 'receipt.jpg' # Path to the image file
img = Image.open(image_path) # Open the image using PIL
img.show() # Display the image

### Perform OCR on the image
# result = ocr.predict(image_path)


# page = result[0] #
# texts = page['rec_texts'] # recognized text strings
# scores = page['rec_scores'] # confidence scores for each text line
# boxes  = page['rec_polys'] #  bounding box coordinates

# for text, score, box in zip(texts, scores, boxes): #  
    # box is a numpy array like [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
#    coords = box.astype(int).tolist()  # convert to normal list of ints
#    print(f"{text:25} | {score:.3f} | {coords}")


# img = page['doc_preprocessor_res']['output_img'] # get the preprocessed image from OCR result

# img_plot = img.copy()

# for text, box in zip(texts, boxes):
#    pts = np.array(box, dtype=int)
#    cv2.polylines(img_plot, [pts], True, (0, 255, 0), 2)
#    x, y = pts[0]
#    cv2.putText(img_plot, text, (x, y - 5), 
#                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

# plt.figure(figsize=(8, 10))
# plt.imshow(cv2.cvtColor(img_plot, cv2.COLOR_BGR2RGB))
# plt.axis("off")
# plt.title("Aligned Bounding Boxes (Processed Image)")
# plt.show()

## ## create a PaddleOCR Tool

from langchain.tools import tool

@tool
def paddle_ocr_read_document(image_path: str) -> List[Dict[str, Any]]:
    """Read an image from the given path and return extracted text with bounding boxes.
    
      Return a list of dicstionaries, each containing: 
        - 'text': the recognized text string
        - 'bbox': bounding box coordinates [x_min, y_min, x_max, y_max] 
        - 'confidence': recognition confidence score (if available) """
    try:
        result = ocr.predict(image_path)
        page = result[0]

        texts = page['rec_texts']
        boxes  = page['dt_polys']
        scores = page.get('rec_scores', [None] * len(texts))  # default to 1.0 if not available

        extracted_items = []

        for text, box, score in zip(texts, boxes, scores):
            x_coords = [point[0] for point in box]
            y_coords = [point[1] for point in box]
            bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

            item = {
                'text': text,
                'bbox': bbox,
            }
            if score is not None:
                item['confidence'] = score

            extracted_items.append(item)
    except Exception as e:
        return [{"error": f"Error reading image: {e}"}]

## Define the list of tools

tools = [paddle_ocr_read_document]

# set up OpenAI GPT model
llm = ChatOpenAI(
    model_name='gpt-5', 
    temperature=0
    )
# create the OPENAI-compatible prompt
prompt = ChatPromptTemplate.from_messages[(
    ("system,"
    "You are a helpful assistant designed to extract informations " +
    " from docuemnts. "
    " You have access to this tool: "
     "Paddle OCR tool to extract raw texts, bounding boxes for "+
            "each text and confidence score from images "
        ),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
)]

# cerate a proper tool-calling agent

agent = create_openai_tools_agent(llm, tools, prompt)

# set up the agent executor to run the tool enabled loop
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

task = """
Process the document at 'receipt.jpg' and evaluate that 
the total is correct.
"""
response = agent_executor.invoke({"input": task})


### RUN PADDLE OCR WITH TABLE and HANDWRITING RECOGNITION

def run_ocr(image_path, ocr_model = ocr, show_text = True):

    Image.open(image_path).show()
    result = ocr.predict(image_path)

    page = result[0]
    texts = page['rec_texts']
    scores = page['rec_scores']
    boxes  = page['rec_polys']          

    for text, score, box in zip(texts, scores, boxes):
        coords = box.astype(int).tolist()
        print(f"{text:25} | {score:.3f} | {coords}")

    img = page['doc_preprocessor_res']['output_img']    
    img_plot = img.copy()

    image_path = Path(image_path)
    output_path = image_path.with_stem(image_path.stem + "_output")
    cv2.imwrite(str(output_path), img)

    for text, box in zip(texts, boxes):
        pts = np.array(box, dtype=int)
        cv2.polylines(img_plot, [pts], True, (0, 255, 0), 2)
        x, y = pts[0]
        if show_text:
            cv2.putText(img_plot, text,
                        (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 0, 0), 2)
            
    plt.figure(figsize=(8, 10))
    plt.imshow(cv2.cvtColor(img_plot, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("Aligned Bounding Boxes (Processed Image)")
    plt.show()

# Table example
run_ocr("table.png") ##give PaddleOCR and the path for your table image

task = """
Extract the Training Cost (FLOPs) for EN-DE for ALL methods from 
the table.png using the OCR tool.
Return as a list with model name and its training cost.
"""

response = agent_executor.invoke({"input": task})   

# Display the results side by side
print("\n" + "─"*35 + " LLM RESULT " + "─"*33)
print("="*80)
print(response["output"])
print("="*80)


# Handwriting example

run_ocr("handwriting.jpg") ##give PaddleOCR and the path for your handwriting image

task = """
Please process the document at 'handwritten.jpg' using ocr 
and extract the following information in JSON format:
- `student name`
- `student answer to all the ten questions`
Do not correct any grammatical errors.
"""

response = agent_executor.invoke({"input": task})

print("\n" + "─"*35 + " LLM RESULT " + "─"*33)
print(response["output"])
print("="*80)

## PADDLE OCR LAYOUT DETECTION EXAMPLE

from paddleocr import LayoutDetection
layout_engine = LayoutDetection() #this function processes the image and detects layout components like text blocks, tables, etc.

def process_document(image_path):
    # get laytout regions
    layout_result = layout_engine.predict(image_path)

    # parse the boxes
    regions = []
    
    for box in layout_result[0]['boxes']:
        regions.append({
            'label': box['label'],
            'score': box['score'],
            'bbox': box['coordinate'],  # [x1, y1, x2, y2]
        })

    # sort by confidence 
    regions = sorted(regions, key=lambda x: x['score'], reverse=True)
    return regions

# Apply layout detection to the econimic report

regions = process_document("report.jpg")

for r in regions:
    print(f"{r['label']:20} score: {r['score']:.3f}  bbox: {[int(x) for x in r['bbox']]}")


def visualize_layout(image_path, min_confidence=0.5):
    
    layout_result = layout_engine.predict(image_path)
    
    img = cv2.imread(image_path)
    img_plot = img.copy()
    
    # Get all unique labels
    labels = list(set(box['label'] for box in layout_result[0]['boxes']))
    
    # Generate colors dynamically from colormap
    cmap = colormaps.get_cmap('tab20') 
    color_map = {}
    for i, label in enumerate(labels):
        rgba = cmap(i % 20)
        # Convert to BGR (0-255) for OpenCV
        color_map[label] = (int(rgba[2]*255), int(rgba[1]*255), int(rgba[0]*255))
    
    for box in layout_result[0]['boxes']:
        if box['score'] < min_confidence:
            continue
            
        label = box['label']
        score = box['score']
        coords = box['coordinate']
        
        color = color_map[label]
        
        x1, y1, x2, y2 = [int(c) for c in coords]
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=int)
        
        cv2.polylines(img_plot, [pts], True, color, 2)
        text = f"{label} ({score:.2f})"
        cv2.putText(img_plot, text, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return img_plot

# Run visualization
result_image = visualize_layout("report.png", min_confidence=0.5)

# Display with matplotlib
plt.figure(figsize=(12, 14))
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("Layout Detection Results")
plt.show()

