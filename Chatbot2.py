import random

def chatbot():
    """
    Project 1: Rule-Based AI Chatbot
    Strictly follows the spec:
    - Handle greetings and exit commands
    - Use if-else logic for responses
    - Run in a continuous loop
    """

    print("=" * 55)
    print("   DecodeLabs AI Chatbot — Project 1")
    print("=" * 55)
    print("   Type 'exit' or 'quit' to end the session.\n")

    # CONTINUOUS LOOP
    while True:

        # INPUT + SANITIZATION
        raw_input_text = input("You: ")
        user_input = raw_input_text.lower().strip()

        # IF-ELSE LOGIC FOR RESPONSES

        # Exit commands
        if user_input in ("exit", "quit", "bye", "goodbye"):
            print("Bot: Goodbye! Keep building and keep learning!")
            print("=" * 55)
            break

        # Greetings
        elif user_input in ("hello", "hi", "hey", "hiya", "yo"):
            responses = [
                "Hello! I'm DecodeLabs Bot. How can I assist you today?",
                "Hi there! Welcome to DecodeLabs.",
                "Hey! Great to see you. What's on your mind?"
            ]
            print("Bot:", random.choice(responses))

        # How are you
        elif user_input in ("how are you", "how's it going", "you good"):
            responses = [
                "I'm running at full capacity! All logic gates operational.",
                "Doing great — zero bugs today!"
            ]
            print("Bot:", random.choice(responses))

        # Identity
        elif user_input in ("who are you", "what are you", "your name"):
            responses = [
                "I'm a Rule-Based AI Chatbot built at DecodeLabs — Project 1!",
                "My name is DecoBot, built with pure Python if-else logic."
            ]
            print("Bot:", random.choice(responses))

        # About DecodeLabs
        elif user_input in ("what is decodelabs", "about decodelabs"):
            responses = [
                "DecodeLabs is an industrial training platform for real-world AI engineering skills.",
                "DecodeLabs trains AI Engineers through hands-on projects like this one!"
            ]
            print("Bot:", random.choice(responses))

        # What is AI
        elif user_input in ("what is ai", "define ai", "explain ai"):
            responses = [
                "AI is the simulation of human intelligence by machines using logic and decision-making.",
                "Artificial Intelligence is about teaching machines to make decisions — starting with rules like me!"
            ]
            print("Bot:", random.choice(responses))

        # Help
        elif user_input in ("help", "what can you do"):
            print("Bot: Try asking me 'hi', 'who are you', 'what is ai', or 'about decodelabs'.")

        # Thanks
        elif user_input in ("thanks", "thank you", "thx"):
            responses = [
                "You're welcome! Happy to help.",
                "Anytime! That's what I'm here for."
            ]
            print("Bot:", random.choice(responses))

        # Empty input
        elif user_input == "":
            print("Bot: I didn't catch that. Please type something!")

        # Fallback
        else:
            responses = [
                "I don't understand that yet. Try 'help' to see what I can do!",
                "Hmm, that's outside my rule set. Ask me something else!",
                "I'm not trained on that. Type 'help' for a list of topics!"
            ]
            print("Bot:", random.choice(responses))

        print()  # blank line for readability


if __name__ == "__main__":
    chatbot()