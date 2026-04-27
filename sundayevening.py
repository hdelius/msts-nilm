import time
import random

activities = [
    "staring at unfinished assignments",
    "making tea you won't finish",
    "rereading the same paragraph",
    "checking the time and sighing",
    "convincing yourself Monday is far away",
    "watching one more episode",
    "opening a textbook, closing it again",
]

moods = ["melancholy", "cozy", "anxious", "contemplative", "resigned", "peaceful"]

def simulate_sunday_evening(duration_minutes=60):
    print("Sunday evening begins...\n")
    elapsed = 0
    while elapsed < duration_minutes:
        mood = random.choice(moods)
        activity = random.choice(activities)
        print(f"[{elapsed:02d}:{random.randint(0,59):02d}] Feeling {mood}. Currently: {activity}.")
        elapsed += random.randint(5, 15)
        time.sleep(0.4)
    print("\nIt is now Monday. The moment has passed.")

if __name__ == "__main__":
    simulate_sunday_evening()
