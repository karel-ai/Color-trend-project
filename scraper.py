"""
scraper.py — Pinterest Color Trend Scraper
==========================================
Script 1/3 du projet Pinterest Color Trend Prediction

Usage:
    python scraper.py --keyword "fashion spring 2026" --limit 50 --headless
    python scraper.py --keyword "interior design" --category "deco" --limit 30
    python scraper.py --mock --limit 100   # Mode sans scraping réel (démo)

Arguments:
    --keyword     Mot-clé de recherche Pinterest (défaut: "color trends 2026")
    --category    Catégorie métier (défaut: même que --keyword)
    --limit       Nombre de pins à collecter (défaut: 50)
    --headless    Lance le navigateur en mode invisible (défaut: True)
    --mock        Génère des données simulées sans accéder à Pinterest
    --db          Chemin de la base SQLite (défaut: colors.db)
"""

import argparse
import sqlite3
import json
import time
import random
import io
import hashlib
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from sklearn.cluster import KMeans


# ─────────────────────────────────────────────────────────────────────────────
#  Utilitaires couleurs
# ─────────────────────────────────────────────────────────────────────────────

def rgb_to_hex(r: int, g: int, b: int) -> str:
    return "#{:02X}{:02X}{:02X}".format(int(r), int(g), int(b))


def color_family(r: int, g: int, b: int) -> str:
    """Associe une couleur RGB à une famille de couleur."""
    # Conversion HSV simplifiée
    r_n, g_n, b_n = r / 255.0, g / 255.0, b / 255.0
    cmax = max(r_n, g_n, b_n)
    cmin = min(r_n, g_n, b_n)
    delta = cmax - cmin

    # Gris / Neutres
    if delta < 0.12 or cmax < 0.2:
        return "Neutral"
    if delta < 0.15 and cmax > 0.75:
        return "White/Cream"

    # Teinte
    if delta == 0:
        hue = 0
    elif cmax == r_n:
        hue = 60 * (((g_n - b_n) / delta) % 6)
    elif cmax == g_n:
        hue = 60 * (((b_n - r_n) / delta) + 2)
    else:
        hue = 60 * (((r_n - g_n) / delta) + 4)

    saturation = 0 if cmax == 0 else delta / cmax

    if saturation < 0.15:
        return "Neutral"

    if hue < 15 or hue >= 345:
        return "Red"
    elif hue < 45:
        return "Orange"
    elif hue < 70:
        return "Yellow"
    elif hue < 150:
        return "Green"
    elif hue < 200:
        return "Teal/Cyan"
    elif hue < 260:
        return "Blue"
    elif hue < 290:
        return "Purple"
    elif hue < 345:
        return "Pink/Magenta"
    return "Neutral"


def color_name_approx(hex_code: str) -> str:
    """Retourne un nom approximatif pour une couleur hex."""
    NAMED_COLORS = {
        "Terracotta": (196, 122, 90),
        "Sage Green": (138, 154, 130),
        "Dusty Rose": (196, 143, 154),
        "Cerulean": (42, 130, 185),
        "Ochre": (199, 160, 50),
        "Burgundy": (128, 0, 32),
        "Cobalt Blue": (0, 71, 171),
        "Moss Green": (100, 120, 60),
        "Blush Pink": (255, 176, 160),
        "Midnight Navy": (25, 35, 70),
        "Warm Ivory": (240, 228, 200),
        "Chocolate Brown": (90, 50, 30),
        "Lavender": (180, 160, 220),
        "Coral": (255, 120, 90),
        "Forest Green": (50, 100, 50),
        "Slate Gray": (100, 110, 120),
        "Peach": (255, 190, 140),
        "Taupe": (160, 140, 120),
        "Electric Blue": (40, 80, 220),
        "Olive": (130, 130, 60),
    }
    r_hex = int(hex_code[1:3], 16)
    g_hex = int(hex_code[3:5], 16)
    b_hex = int(hex_code[5:7], 16)

    best_name, best_dist = "Custom", float("inf")
    for name, (nr, ng, nb) in NAMED_COLORS.items():
        dist = math.sqrt((r_hex - nr) ** 2 + (g_hex - ng) ** 2 + (b_hex - nb) ** 2)
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


# ─────────────────────────────────────────────────────────────────────────────
#  Extraction des couleurs d'une image
# ─────────────────────────────────────────────────────────────────────────────

def extract_colors_from_url(image_url: str, n_colors: int = 5) -> list[dict]:
    """Télécharge une image et extrait ses couleurs dominantes via KMeans."""
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
            )
        }
        response = requests.get(image_url, headers=headers, timeout=10)
        response.raise_for_status()
        img = Image.open(io.BytesIO(response.content)).convert("RGB")
        img = img.resize((150, 150))  # Réduction pour rapidité
        pixels = np.array(img).reshape(-1, 3).astype(float)

        # Filtre pixels trop proches du blanc/noir pur
        mask = np.all((pixels > 20) & (pixels < 240), axis=1)
        pixels = pixels[mask]
        if len(pixels) < n_colors:
            return []

        kmeans = KMeans(n_clusters=n_colors, n_init=5, random_state=42)
        kmeans.fit(pixels)
        centers = kmeans.cluster_centers_
        labels = kmeans.labels_

        results = []
        for i, center in enumerate(centers):
            r, g, b = int(center[0]), int(center[1]), int(center[2])
            cluster_size = np.sum(labels == i)
            freq = cluster_size / len(pixels)
            hex_code = rgb_to_hex(r, g, b)
            results.append({
                "hex": hex_code,
                "r": r, "g": g, "b": b,
                "frequency": round(freq, 4),
                "family": color_family(r, g, b),
            })

        # Tri par fréquence décroissante
        results.sort(key=lambda x: x["frequency"], reverse=True)
        return results

    except Exception as e:
        print(f"  ⚠️  Impossible d'extraire les couleurs: {e}")
        return []


# ─────────────────────────────────────────────────────────────────────────────
#  Scraping Pinterest (Playwright)
# ─────────────────────────────────────────────────────────────────────────────

def scrape_pinterest(keyword: str, limit: int, headless: bool = True) -> list[dict]:
    """Scrape Pinterest pour un mot-clé et retourne une liste de pins avec image_url."""
    try:
        from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout
    except ImportError:
        print("❌ Playwright non installé. Lancez: pip install playwright && python -m playwright install chromium")
        return []

    pins = []
    enhanced_keyword = keyword if any(k in keyword.lower() for k in ["fashion", "clothes", "outfit", "vêtement", "mode"]) else f"{keyword} fashion clothes outfit runway"
    search_url = f"https://www.pinterest.com/search/pins/?q={enhanced_keyword.replace(' ', '%20')}&rs=typed"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 900},
        )
        page = context.new_page()

        try:
            print(f"  🌐 Navigation vers Pinterest: {search_url}")
            page.goto(search_url, wait_until="networkidle", timeout=30000)
            time.sleep(3)

            # Scroll pour charger plus de pins
            collected_urls = set()
            scroll_attempts = 0
            max_scrolls = max(5, limit // 8)

            while len(collected_urls) < limit and scroll_attempts < max_scrolls:
                # Récupère les images de pins
                images = page.query_selector_all("img[src*='pinimg.com']")
                for img in images:
                    src = img.get_attribute("src")
                    if src and "236x" in src:
                        # Upgrade résolution
                        src_high = src.replace("236x", "564x")
                        pin_id = hashlib.md5(src.encode()).hexdigest()[:16]
                        if pin_id not in collected_urls:
                            collected_urls.add(pin_id)
                            pins.append({"id": pin_id, "image_url": src_high})
                    if len(collected_urls) >= limit:
                        break

                print(f"  📌 {len(collected_urls)} pins collectés (scroll {scroll_attempts + 1}/{max_scrolls})")
                page.evaluate("window.scrollBy(0, window.innerHeight * 3)")
                time.sleep(2)
                scroll_attempts += 1

        except PWTimeout:
            print("  ⚠️  Timeout Pinterest — essayez le mode --mock")
        except Exception as e:
            print(f"  ⚠️  Erreur scraping: {e}")
        finally:
            browser.close()

    return pins[:limit]


# ─────────────────────────────────────────────────────────────────────────────
#  Mode Mock — Données simulées réalistes
# ─────────────────────────────────────────────────────────────────────────────

MOCK_PALETTE_POOLS = {
    "fashion": [
        (196, 122, 90, "Terracotta"), (138, 154, 130, "Sage Green"),
        (196, 143, 154, "Dusty Rose"), (25, 35, 70, "Midnight Navy"),
        (240, 228, 200, "Warm Ivory"), (128, 0, 32, "Burgundy"),
        (255, 176, 160, "Blush Pink"), (199, 160, 50, "Ochre"),
        (180, 160, 220, "Lavender"), (255, 120, 90, "Coral"),
    ],
    "interior": [
        (90, 50, 30, "Chocolate Brown"), (100, 120, 60, "Moss Green"),
        (160, 140, 120, "Taupe"), (240, 228, 200, "Warm Ivory"),
        (100, 110, 120, "Slate Gray"), (42, 130, 185, "Cerulean"),
        (138, 154, 130, "Sage Green"), (196, 122, 90, "Terracotta"),
        (180, 160, 220, "Lavender"), (50, 100, 50, "Forest Green"),
    ],
    "default": [
        (196, 122, 90, "Terracotta"), (138, 154, 130, "Sage Green"),
        (42, 130, 185, "Cerulean"), (199, 160, 50, "Ochre"),
        (128, 0, 32, "Burgundy"), (255, 176, 160, "Blush Pink"),
        (25, 35, 70, "Midnight Navy"), (160, 140, 120, "Taupe"),
        (255, 120, 90, "Coral"), (180, 160, 220, "Lavender"),
        (100, 120, 60, "Moss Green"), (90, 50, 30, "Chocolate Brown"),
        (240, 228, 200, "Warm Ivory"), (130, 130, 60, "Olive"),
        (40, 80, 220, "Electric Blue"),
    ],
}


def generate_mock_pins(keyword: str, category: str, limit: int) -> list[dict]:
    """Génère des pins simulés avec couleurs réalistes."""
    random.seed(hash(keyword) % 10000)

    # Choisit la palette selon la catégorie
    pool_key = "default"
    for key in MOCK_PALETTE_POOLS:
        if key in category.lower() or key in keyword.lower():
            pool_key = key
            break
    palette = MOCK_PALETTE_POOLS[pool_key]

    pins = []
    for i in range(limit):
        pin_id = f"mock_{keyword[:6]}_{i:04d}"
        # Chaque pin a 3-5 couleurs dominantes
        n_colors = random.randint(3, 5)
        chosen = random.choices(palette, k=n_colors)

        colors = []
        remaining = 1.0
        for j, (r_base, g_base, b_base, _) in enumerate(chosen):
            # Variation aléatoire autour de la couleur de base
            r = max(0, min(255, r_base + random.randint(-20, 20)))
            g = max(0, min(255, g_base + random.randint(-20, 20)))
            b = max(0, min(255, b_base + random.randint(-20, 20)))

            if j == len(chosen) - 1:
                freq = remaining
            else:
                freq = round(random.uniform(0.1, remaining - 0.05 * (len(chosen) - j - 1)), 4)
                remaining -= freq

            hex_code = rgb_to_hex(r, g, b)
            colors.append({
                "hex": hex_code,
                "r": r, "g": g, "b": b,
                "frequency": freq,
                "family": color_family(r, g, b),
            })

        pins.append({
            "id": pin_id,
            "image_url": f"mock://pinterest.com/pin/{pin_id}",
            "colors": colors,
        })
        time.sleep(0)  # Simuler une latence

    return pins


# ─────────────────────────────────────────────────────────────────────────────
#  Base de données SQLite
# ─────────────────────────────────────────────────────────────────────────────

def init_db(db_path: str) -> sqlite3.Connection:
    """Initialise la base SQLite et crée les tables."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS pins (
            id          TEXT PRIMARY KEY,
            keyword     TEXT NOT NULL,
            category    TEXT NOT NULL,
            image_url   TEXT,
            scraped_at  TEXT NOT NULL,
            is_mock     INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS colors (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            pin_id      TEXT NOT NULL,
            hex_code    TEXT NOT NULL,
            r           INTEGER NOT NULL,
            g           INTEGER NOT NULL,
            b           INTEGER NOT NULL,
            frequency   REAL NOT NULL,
            family      TEXT,
            FOREIGN KEY (pin_id) REFERENCES pins(id)
        );

        CREATE INDEX IF NOT EXISTS idx_colors_pin   ON colors(pin_id);
        CREATE INDEX IF NOT EXISTS idx_colors_hex   ON colors(hex_code);
        CREATE INDEX IF NOT EXISTS idx_colors_family ON colors(family);
        CREATE INDEX IF NOT EXISTS idx_pins_keyword ON pins(keyword);
        CREATE INDEX IF NOT EXISTS idx_pins_category ON pins(category);
    """)
    conn.commit()
    return conn


def save_pin(conn: sqlite3.Connection, pin_id: str, keyword: str, category: str,
             image_url: str, colors: list[dict], is_mock: bool = False):
    """Sauvegarde un pin et ses couleurs dans la base."""
    scraped_at = datetime.now(timezone.utc).isoformat()
    try:
        conn.execute(
            "INSERT OR IGNORE INTO pins (id, keyword, category, image_url, scraped_at, is_mock) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (pin_id, keyword, category, image_url, scraped_at, int(is_mock))
        )
        for color in colors:
            conn.execute(
                "INSERT INTO colors (pin_id, hex_code, r, g, b, frequency, family) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (pin_id, color["hex"], color["r"], color["g"], color["b"],
                 color["frequency"], color.get("family", "Unknown"))
            )
        conn.commit()
    except sqlite3.IntegrityError:
        pass  # Pin déjà présent — on ignore


# ─────────────────────────────────────────────────────────────────────────────
#  Point d'entrée principal
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pinterest Color Trend Scraper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--keyword",  default="color trends 2026",
                        help="Mot-clé de recherche Pinterest")
    parser.add_argument("--category", default=None,
                        help="Catégorie métier (défaut: même que --keyword)")
    parser.add_argument("--limit",    type=int, default=50,
                        help="Nombre de pins à collecter")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True,
                        help="Navigateur invisible (défaut: True)")
    parser.add_argument("--mock",     action="store_true",
                        help="Génère des données simulées (mode démo)")
    parser.add_argument("--db",       default="colors.db",
                        help="Chemin de la base SQLite")
    args = parser.parse_args()

    category = args.category or args.keyword
    db_path = Path(args.db)

    print("=" * 60)
    print("🎨  Pinterest Color Trend Scraper")
    print("=" * 60)
    print(f"  Mot-clé  : {args.keyword}")
    print(f"  Catégorie: {category}")
    print(f"  Limite   : {args.limit} pins")
    print(f"  Mode     : {'🤖 Mock (simulation)' if args.mock else '🌐 Pinterest live'}")
    print(f"  Base DB  : {db_path.resolve()}")
    print("-" * 60)

    # Init DB
    conn = init_db(str(db_path))
    print(f"✅ Base SQLite initialisée: {db_path}")

    if args.mock:
        # ── Mode Mock ──────────────────────────────────────────────────
        print(f"\n🤖 Génération de {args.limit} pins simulés...")
        pins = generate_mock_pins(args.keyword, category, args.limit)
        saved = 0
        for pin in pins:
            save_pin(conn, pin["id"], args.keyword, category,
                     pin["image_url"], pin["colors"], is_mock=True)
            saved += 1
            if saved % 10 == 0:
                print(f"  ✅ {saved}/{args.limit} pins sauvegardés")

        print(f"\n✅ {saved} pins simulés enregistrés dans {db_path}")

    else:
        # ── Mode Scraping réel ─────────────────────────────────────────
        print(f"\n🌐 Scraping Pinterest: '{args.keyword}'...")
        raw_pins = scrape_pinterest(args.keyword, args.limit, args.headless)

        if not raw_pins:
            print("⚠️  Aucun pin collecté. Essayez --mock pour une démo.")
            conn.close()
            return

        print(f"\n🎨 Extraction des couleurs de {len(raw_pins)} pins...")
        saved = 0
        for i, pin in enumerate(raw_pins, 1):
            print(f"  [{i}/{len(raw_pins)}] {pin['image_url'][:60]}...")
            colors = extract_colors_from_url(pin["image_url"], n_colors=5)
            if colors:
                save_pin(conn, pin["id"], args.keyword, category,
                         pin["image_url"], colors, is_mock=False)
                saved += 1
            time.sleep(random.uniform(0.5, 1.5))  # Rate limiting respectueux

        print(f"\n✅ {saved}/{len(raw_pins)} pins avec couleurs enregistrés")

    # Statistiques finales
    total_pins   = conn.execute("SELECT COUNT(*) FROM pins").fetchone()[0]
    total_colors = conn.execute("SELECT COUNT(*) FROM colors").fetchone()[0]
    print("\n📊 Statistiques de la base:")
    print(f"   Pins total  : {total_pins}")
    print(f"   Couleurs    : {total_colors}")
    print(f"   Familles    : {', '.join(r[0] for r in conn.execute('SELECT DISTINCT family FROM colors ORDER BY family').fetchall())}")
    print("\n🚀 Prochaine étape: python analyze.py")
    conn.close()


if __name__ == "__main__":
    main()
