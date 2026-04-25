"""
Collects app data from Google Play Store via google-play-scraper.

Usage:
    python3 src/parser.py --output data/raw/apps.csv --target 10000
    # Если прервалось — дозапуск (уже скачанные пропускаются):
    python3 src/parser.py --output data/raw/apps.csv --target 10000 --resume
"""

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
from google_play_scraper import app, search
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SEARCH_QUERIES = [
    # Games
    "puzzle game", "action game", "rpg game", "strategy game", "arcade game",
    "racing game", "casual game", "adventure game", "simulation game", "sports game",
    "tower defense", "card game", "board game", "word game", "trivia game",
    "shooting game", "zombie game", "farming game", "city builder", "match 3 game",
    "idle clicker", "endless runner", "platformer game", "fighting game", "escape room game",
    "hidden object", "merge game", "bubble shooter", "solitaire", "chess game",
    "sudoku", "crossword", "mahjong", "slot machine", "poker game",
    # Education
    "language learning", "math kids", "coding for kids", "online courses", "flashcards study",
    "reading app", "science learning", "history quiz", "dictionary", "typing practice",
    "algebra help", "geometry app", "chemistry study", "biology quiz", "physics learning",
    "spelling app", "vocabulary builder", "grammar checker", "writing practice", "memory training",
    "iq test", "brain training", "logic puzzles", "mental math", "speed reading",
    "kids abc", "preschool learning", "homeschool app", "college prep", "gre practice",
    # Tools & Productivity
    "file manager", "pdf reader", "password manager", "task manager", "notes app",
    "barcode scanner", "calculator", "translator app", "clipboard manager", "vpn app",
    "screen recorder", "system cleaner", "battery saver", "antivirus", "app locker",
    "reminder app", "calendar app", "to do list", "habit tracker app", "time tracker",
    "document scanner", "zip extractor", "text editor", "markdown editor", "code editor",
    "clipboard", "alarm app", "widget app", "launcher android", "keyboard app",
    # Social & Communication
    "messaging app", "video call", "social network", "dating app", "forum community",
    "group chat", "voice chat", "anonymous chat", "friend finder", "local events",
    "live chat", "video dating", "pen pal", "language exchange", "neighborhood app",
    "professional network", "hobby community", "meetup app", "party app", "fan community",
    # Finance
    "budget tracker", "expense manager", "stock market", "cryptocurrency", "banking app",
    "invoice generator", "tax calculator", "savings app", "investment tracker", "money transfer",
    "bill reminder", "receipt scanner", "financial planner", "loan calculator", "net worth tracker",
    "bitcoin wallet", "forex trading", "mutual funds", "gold price", "real estate investment",
    # Health & Fitness
    "workout tracker", "running app", "yoga app", "meditation", "calorie counter",
    "step counter", "sleep tracker", "water reminder", "diet plan", "mental health",
    "gym app", "home workout", "weight loss", "6 pack abs", "muscle building",
    "period tracker", "pregnancy app", "blood pressure", "heart rate", "diabetes tracker",
    "anxiety relief", "stress relief", "breathing exercise", "stretching app", "pilates app",
    # Shopping
    "online shopping", "price comparison", "coupon app", "grocery list", "fashion app",
    "second hand buy", "auction app", "wishlist", "cashback app", "delivery tracker",
    "clothing app", "shoe store", "electronics shop", "beauty products", "book store",
    "thrift store", "resell app", "gift cards", "loyalty rewards", "flash deals",
    # Entertainment
    "video streaming", "podcast app", "comics reader", "ebook reader", "music player",
    "karaoke app", "live streaming", "tv shows", "anime app", "radio app",
    "scary stories", "jokes app", "meme generator", "magic tricks", "optical illusion",
    "sound board", "prank app", "fun facts", "riddles app", "tarot cards",
    # Travel
    "flight booking", "hotel finder", "maps navigation", "travel guide", "currency converter",
    "taxi booking", "road trip", "camping app", "visa application", "language translator travel",
    "offline maps", "travel journal", "packing list", "hostel booking", "tour guide",
    "train tickets", "bus booking", "rental car", "travel insurance", "trip planner",
    # Food & Drink
    "recipe app", "food delivery", "restaurant finder", "calorie food", "cocktail recipes",
    "coffee app", "meal planner", "wine guide", "cooking timer", "nutrition tracker",
    "vegan recipes", "keto diet", "smoothie recipes", "baking app", "meal prep",
    "grocery delivery", "food logging", "intermittent fasting", "water intake", "vitamin tracker",
    # Photography
    "photo editor", "camera app", "collage maker", "filter effects", "selfie app",
    "video editor", "gif maker", "wallpaper app", "drawing app", "screenshot tool",
    "photo album", "face swap", "background remover", "cartoon photo", "sketch photo",
    "hdr camera", "manual camera", "long exposure", "time lapse", "beauty camera",
    # Music
    "music streaming", "guitar tuner", "piano app", "drum machine", "music production",
    "ringtone maker", "sound recorder", "music quiz", "chord finder", "beat maker",
    "metronome app", "sheet music", "ukulele app", "bass guitar", "vocal trainer",
    "dj mixer", "loop station", "music theory", "ear training", "music notation",
    # Sports
    "football scores", "basketball stats", "fitness challenge", "cycling tracker", "swimming app",
    "tennis scores", "golf app", "yoga poses", "home workout", "sports news",
    "baseball scores", "soccer live", "nba app", "nfl stats", "formula 1",
    "boxing timer", "wrestling app", "volleyball scores", "cricket scores", "rugby app",
    # News & Magazines
    "news reader", "rss feed", "newspaper app", "tech news", "sports news app",
    "weather forecast", "local news", "breaking news", "news aggregator", "magazine reader",
    "science news", "politics news", "business news", "entertainment news", "world news",
    "podcast news", "video news", "fact check", "newsletter", "opinion blog",
    # Lifestyle
    "habit tracker", "journal app", "astrology app", "home design", "plant care",
    "pet app", "baby tracker", "wedding planner", "gift ideas", "minimalism app",
    "interior design", "feng shui", "numerology", "dream journal", "vision board",
    "declutter app", "zen app", "positive affirmations", "gratitude journal", "self improvement",
    # Weather
    "weather app", "weather radar", "storm tracker", "hurricane tracker", "snow forecast",
    "uv index", "air quality", "pollen count", "tide chart", "moon phase",
    # Personalization
    "icon pack", "live wallpaper", "theme app", "font changer", "status bar",
    "notification manager", "gesture app", "screen dimmer", "night mode", "dark theme",
    # Miscellaneous
    "qr code scanner", "flashlight app", "compass app", "ruler app", "speedometer",
    "noise meter", "magnifier app", "mirror app", "level app", "unit converter",
    "age calculator", "bmi calculator", "tip calculator", "discount calculator", "grade calculator",
    "random name picker", "decision maker", "coin flip", "dice roller", "spinner wheel",
    "contacts backup", "sms backup", "photo backup", "cloud storage", "wifi analyzer",
]


def collect_apps(target: int = 10_000, sleep_between: float = 0.2, seen_ids: set = None) -> pd.DataFrame:
    if seen_ids is None:
        seen_ids = set()

    all_apps = []
    pbar = tqdm(total=target - len(seen_ids), desc="Collecting apps")

    for query in SEARCH_QUERIES:
        if len(all_apps) + len(seen_ids) >= target:
            break

        try:
            results = search(query, n_hits=30, lang="en", country="us")
        except Exception as exc:
            logger.warning("Search failed for '%s': %s", query, exc)
            time.sleep(2)
            continue

        for item in results:
            if len(all_apps) + len(seen_ids) >= target:
                break

            app_id = item.get("appId")
            if not app_id or app_id in seen_ids:
                continue
            seen_ids.add(app_id)

            try:
                detail = app(app_id, lang="en", country="us")
                all_apps.append(detail)
                pbar.update(1)
            except Exception as exc:
                logger.debug("Skipping %s: %s", app_id, exc)

            time.sleep(sleep_between)

    pbar.close()
    logger.info("Collected %d new apps (total seen: %d)", len(all_apps), len(seen_ids))
    return pd.DataFrame(all_apps)


def save(df: pd.DataFrame, path: str, append: bool = False) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if append and out.exists():
        existing = pd.read_csv(out, low_memory=False)
        df = pd.concat([existing, df], ignore_index=True)
        logger.info("Appended — total rows: %d", len(df))
    df.to_csv(out, index=False)
    logger.info("Saved to %s", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect Google Play app data")
    parser.add_argument("--output", default="data/raw/apps.csv")
    parser.add_argument("--target", type=int, default=10_000)
    parser.add_argument("--resume", action="store_true", help="Append to existing file")
    args = parser.parse_args()

    seen: set = set()
    if args.resume and Path(args.output).exists():
        existing_df = pd.read_csv(args.output, low_memory=False)
        if "appId" in existing_df.columns:
            seen = set(existing_df["appId"].dropna().tolist())
        logger.info("Resuming: %d apps already collected", len(seen))

    df = collect_apps(target=args.target, seen_ids=seen)
    save(df, args.output, append=args.resume)
