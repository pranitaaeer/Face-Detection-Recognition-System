
from face_detection import run_detection
from face_recognition import run_recognition
from train import train_model


def main():

    while True:

        print("\n================================")
        print(" FACE DETECTION & RECOGNITION")
        print("================================")

        print("1. Face Detection")
        print("2. Train Face Recognition Model")
        print("3. Face Recognition")
        print("4. Exit")

        choice = input("\nEnter your choice: ")

        if choice == "1":

            run_detection()

        elif choice == "2":

            train_model()

        elif choice == "3":

            run_recognition()

        elif choice == "4":

            print("Application closed!")
            break

        else:

            print("Invalid choice! Try again.")


if __name__ == "__main__":
    main()
