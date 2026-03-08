from transformers import pipeline

# Load emotion detection model
emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base"
)

print("Emotion Detection System")
print("Type 'exit' to stop\n")

while True:
    
    # Take input from user
    user_text = input("Enter your message: ")

    # Exit condition
    if user_text.lower() == "exit":
        print("Program stopped.")
        break

    # Analyze emotion
    result = emotion_model(user_text)

    emotion = result[0]['label']
    confidence = result[0]['score']

    # Display result
    print("Detected Emotion:", emotion)
    print("Confidence:", round(confidence * 100, 2), "%")
    print()