from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
import os

#tool definitions
summarize_text = {
    "name": "summarize_text",
    "description": "Summarizes text into concise and digestible ideas.",
    "parameters": {
        "type": "object",
        "properties": {
            "output": {
                "type": "string",
                "description": "Final output of summarized text.",
            },
        },
        "required": ["output"],
    },
}

transcribe_image = {
    "name": "transcribe_image",
    "description": "Extracts text from an image file like handwritten notes.",
    "parameters": {
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": "Path to the image file to transcribe.",
            },
            "output": {
                "type": "string",
                "description": "Text extracted from the image.",
            },
        },
        "required": ["image_path", "output"],
    },
}

generate_study_quiz = {
    "name": "generate_study_quiz",
    "description": "Generates a short quiz based on summarized material.",
    "parameters": {
        "type": "object",
        "properties": {
            "quiz": {
                "type": "string",
                "description": "A short quiz (3-5 questions) with answers based on the summarized text.",
            },
        },
        "required": ["quiz"],
    },
}

save_results = {
    "name": "save_results",
    "description": "Saves summaries and quizzes to a text file.",
    "parameters": {
        "type": "object",
        "properties": {
            "filename": {
                "type": "string", 
                "description": "The output filename."
                },
        },
        "required": ["filename"],
    },
}

generate_infographic = {
    "name": "generate_infographic",
    "description": "Generates an infographic image visualizing the summarized information.",
    "parameters": {
        "type": "object",
        "properties": {
            "filename": {
                "type": "string",
                "description": "The saved infographic image filename.",
            },
        },
        "required": ["filename"],
    },
}

#function definitions 
def summarize_text_func(input_text: str) -> dict[str, str]:
    """Summarize input text using gemini."""
    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Content(
                role="user",
                parts=[types.Part(text=f"Summarize this text clearly:\n{input_text}")]
            )
        ],
    )
    return {"output": response.text.strip()}

def transcribe_image_func(image_path: str) -> dict[str, str]:
    """Extract text from image using gemini."""
    client = genai.Client()
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part(text="Extract all visible text from this image."),
                    types.Part(inline_data=types.Blob(mime_type="image/png", data=image_bytes)),
                ],
            )
        ],
    )
    return {"output": response.text.strip()}

def generate_study_quiz_func(summary_text: str) -> dict[str, str]:
    """Create a quiz from summarized text."""
    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Content(
                role="user",
                parts=[types.Part(
                    text=f"Create a short 5-question quiz with answers based on this summary:\n\n{summary_text}"
                )]
            )
        ],
    )
    return {"quiz": response.text.strip()}

def save_results_func(summary: str, quiz: str):
    """Save summary and quiz results to a text file."""
    filename = f"study_results.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write("=== Study Summary ===\n")
        f.write((summary or "!No summary generated yet!") + "\n\n")
        f.write("=== Study Quiz ===\n")
        f.write((quiz or "!No quiz generated yet") + "\n")

    print(f"Results saved as: {filename}")
    return {"filename": filename}


def generate_infographic_func(summary_text: str) -> dict[str, str]:
    """Generate an infographic image visualizing the summary."""
    client = genai.Client()
    prompt = f"Create a clean, educational infographic summarizing the following information:\n\n{summary_text}\n\nUse readable text, simple layout, and light academic design."
    response = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=[prompt],
    )

    filename = "infographic.png"
    image_saved = False
    for part in response.candidates[0].content.parts:
        if part.text is not None:
            print(part.text)
        elif part.inline_data is not None:
            image = Image.open(BytesIO(part.inline_data.data))
            image.save(filename)
            print(f"Infographic saved as {filename}")
            image_saved = True
    if not image_saved:
        print("No image data was returned from the model.")
        return {"filename": None}

    return {"filename": filename}


client = genai.Client()
tools = types.Tool(
    function_declarations=[
        summarize_text,
        transcribe_image,
        generate_study_quiz,
        save_results,
        generate_infographic,
    ]
)
config = types.GenerateContentConfig(tools=[tools])

#main loop
def main():
    summary_text = ""
    quiz_text = ""
    cont = True

    while cont:
        print("\nStudy Assistant Options:")
        print("1. Summarize text")
        print("2. Summarize notes from an image")
        print("3. Generate a study quiz")
        print("4. Save results to a text file")
        print("5. Generate infographic from summary")
        print("6. Quit")
        choice = input("\nEnter 1-6: ").strip()

        if choice == "1":
            text = input("\nEnter text to summarize:\n")
            print("\nSummarizing text...")
            summary = summarize_text_func(text)
            print("\nSummary:\n", summary["output"])

        elif choice == "2":
            image_file = input("\nEnter image filename: ").strip()
            print("\nTranscribing image...")
            transcription = transcribe_image_func(image_file)
            print("\nExtracted Text:\n", transcription["output"])
            print("\nSummarizing text...")
            summary = summarize_text_func(transcription["output"])
            summary_text = summary["output"]
            print("\nSummary:\n", summary_text)

        elif choice == "3":
            if not summary_text:
                base = input("\nNo summary text generated yet, enter text or sumary to base quiz on:\n")
            else:
                use_existing = input("\nUse the current summary to make the quiz? (y/n): ").strip().lower()
                base = summary_text if use_existing == "y" else input("\nEnter new text: ")
            print("\nGenerating quiz...")
            quiz = generate_study_quiz_func(base)
            quiz_text = quiz["quiz"]
            print("\nStudy Quiz:\n", quiz_text)

        elif choice == "4":
            if not summary_text and not quiz_text:
                print("\nNo summary or quiz text generated yet, please generate something first")
            else:
                print("\nSaving results...")
                save_results_func(summary_text, quiz_text)

        elif choice == "5":
            if not summary_text:
                print("\nNo summary text generated yet, please generate something first")
            else:
                print("\nGenerating infographic image...")
                generate_infographic_func(summary_text)

        elif choice == "6":
            cont = False

        else:
            print("Invalid option.")

if __name__ == "__main__":
    main()
