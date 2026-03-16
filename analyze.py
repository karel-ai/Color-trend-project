"""
analyze.py — Pinterest Color Trend Analyzer
============================================
Script 2/3 du projet Pinterest Color Trend Prediction

Lit la base colors.db générée par scraper.py, calcule les tendances
couleurs et exporte les résultats dans results.json.

Usage:
    python analyze.py
    python analyze.py --db colors.db --output results.json
    python analyze.py --category "fashion"
    python analyze.py --top 20

Arguments:
    --db        Chemin de la base SQLite (défaut: colors.db)
    --output    Fichier JSON de sortie (défaut: results.json)
    --category  Filtrer par catégorie (défaut: toutes)
    --keyword   Filtrer par mot-clé (défaut: tous)
    --top       Nombre de couleurs top à inclure (défaut: 15)
"""

import argparse
import sqlite3
import json
import math
import colorsys
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
#  Utilitaires couleurs
# ─────────────────────────────────────────────────────────────────────────────

NAMED_COLORS = {
    "Terracotta":      (196, 122, 90),
    "Sage Green":      (138, 154, 130),
    "Dusty Rose":      (196, 143, 154),
    "Cerulean":        (42,  130, 185),
    "Ochre":           (199, 160, 50),
    "Burgundy":        (128, 0,   32),
    "Cobalt Blue":     (0,   71,  171),
    "Moss Green":      (100, 120, 60),
    "Blush Pink":      (255, 176, 160),
    "Midnight Navy":   (25,  35,  70),
    "Warm Ivory":      (240, 228, 200),
    "Chocolate Brown": (90,  50,  30),
    "Lavender":        (180, 160, 220),
    "Coral":           (255, 120, 90),
    "Forest Green":    (50,  100, 50),
    "Slate Gray":      (100, 110, 120),
    "Peach":           (255, 190, 140),
    "Taupe":           (160, 140, 120),
    "Electric Blue":   (40,  80,  220),
    "Olive":           (130, 130, 60),
    "Cream":           (255, 253, 230),
    "Charcoal":        (54,  69,  79),
    "Mauve":           (176, 110, 130),
    "Caramel":         (200, 135, 70),
    "Denim Blue":      (90,  120, 160),
}


def color_distance(r1, g1, b1, r2, g2, b2) -> float:
    return math.sqrt((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2)


def nearest_color_name(r: int, g: int, b: int) -> str:
    best_name, best_dist = "Custom", float("inf")
    for name, (nr, ng, nb) in NAMED_COLORS.items():
        dist = color_distance(r, g, b, nr, ng, nb)
        if dist < best_dist:
            best_dist = dist
            best_name = name
    # Seuil : si trop éloigné de tous les noms connus → "Custom"
    return best_name if best_dist < 80 else "Custom"


def color_family(r: int, g: int, b: int) -> str:
    r_n, g_n, b_n = r / 255.0, g / 255.0, b / 255.0
    h, s, v = colorsys.rgb_to_hsv(r_n, g_n, b_n)
    hue = h * 360

    if v < 0.15:
        return "Dark/Black"
    if v > 0.9 and s < 0.1:
        return "White/Cream"
    if s < 0.12:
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


def rgb_to_hsl(r: int, g: int, b: int) -> tuple:
    h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
    return round(h * 360, 1), round(s * 100, 1), round(l * 100, 1)


# ─────────────────────────────────────────────────────────────────────────────
#  Clustering de couleurs similaires
# ─────────────────────────────────────────────────────────────────────────────

def cluster_similar_colors(color_records: list[dict], threshold: float = 40.0) -> list[dict]:
    """
    Regroupe les couleurs visuellement proches et accumule leurs fréquences.
    Retourne une liste de clusters triés par score descendant.
    """
    clusters = []

    for rec in color_records:
        r, g, b = rec["r"], rec["g"], rec["b"]
        placed = False
        for cluster in clusters:
            cr, cg, cb = cluster["r"], cluster["g"], cluster["b"]
            if color_distance(r, g, b, cr, cg, cb) < threshold:
                # Fusion pondérée
                total_weight = cluster["count"] + rec["count"]
                cluster["r"] = int((cr * cluster["count"] + r * rec["count"]) / total_weight)
                cluster["g"] = int((cg * cluster["count"] + g * rec["count"]) / total_weight)
                cluster["b"] = int((cb * cluster["count"] + b * rec["count"]) / total_weight)
                cluster["raw_score"]   += rec["raw_score"]
                cluster["count"]       += rec["count"]
                cluster["pin_count"]   += rec["pin_count"]
                placed = True
                break
        if not placed:
            clusters.append(dict(rec))

    # Recalcul hex après clustering
    for c in clusters:
        c["hex"] = "#{:02X}{:02X}{:02X}".format(c["r"], c["g"], c["b"])
        c["family"] = color_family(c["r"], c["g"], c["b"])
        c["name"] = nearest_color_name(c["r"], c["g"], c["b"])

    return clusters


# ─────────────────────────────────────────────────────────────────────────────
#  Analyse principale
# ─────────────────────────────────────────────────────────────────────────────

def analyze(db_path: str, category_filter: str | None, keyword_filter: str | None, top_n: int) -> dict:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # ── Filtres ────────────────────────────────────────────────────────────
    where_clauses = []
    params = []
    if category_filter:
        where_clauses.append("p.category = ?")
        params.append(category_filter)
    if keyword_filter:
        where_clauses.append("p.keyword = ?")
        params.append(keyword_filter)
    where_sql = "WHERE " + " AND ".join(where_clauses) if where_clauses else ""

    # ── Métadonnées ────────────────────────────────────────────────────────
    meta = conn.execute(f"""
        SELECT COUNT(DISTINCT p.id) as total_pins,
               COUNT(DISTINCT p.keyword) as total_keywords,
               COUNT(DISTINCT p.category) as total_categories,
               MIN(p.scraped_at) as first_scrape,
               MAX(p.scraped_at) as last_scrape
        FROM pins p {where_sql}
    """, params).fetchone()

    keywords  = [r[0] for r in conn.execute(
        f"SELECT DISTINCT p.keyword FROM pins p {where_sql}", params).fetchall()]
    categories = [r[0] for r in conn.execute(
        f"SELECT DISTINCT p.category FROM pins p {where_sql}", params).fetchall()]

    # ── Agrégation couleurs ────────────────────────────────────────────────
    # Score brut = somme(frequency * nombre_de_pins_distincts)
    color_rows = conn.execute(f"""
        SELECT
            c.hex_code,
            AVG(c.r) as r, AVG(c.g) as g, AVG(c.b) as b,
            SUM(c.frequency) as raw_score,
            COUNT(DISTINCT c.pin_id) as pin_count,
            COUNT(*) as count,
            c.family
        FROM colors c
        JOIN pins p ON c.pin_id = p.id
        {where_sql}
        GROUP BY c.hex_code
        ORDER BY raw_score DESC
    """, params).fetchall()

    color_list = []
    for row in color_rows:
        r, g, b = int(row["r"]), int(row["g"]), int(row["b"])
        color_list.append({
            "hex": row["hex_code"],
            "r": r, "g": g, "b": b,
            "raw_score": float(row["raw_score"]),
            "pin_count": int(row["pin_count"]),
            "count": int(row["count"]),
            "family": color_family(r, g, b),
        })

    # ── Clustering couleurs proches ────────────────────────────────────────
    print(f"  🔍 {len(color_list)} couleurs brutes → clustering...")
    clustered = cluster_similar_colors(color_list, threshold=35.0)
    clustered.sort(key=lambda x: x["raw_score"], reverse=True)

    # ── Score final normalisé 0-100 (Heuristique) ──────────────────────────
    max_score = clustered[0]["raw_score"] if clustered else 1.0
    for rank, c in enumerate(clustered, 1):
        c["initial_score"] = round((c["raw_score"] / max_score) * 100, 1)
        c["rank"] = rank
        h, s, l = rgb_to_hsl(c["r"], c["g"], c["b"])
        c["hsl"] = {"h": h, "s": s, "l": l}

    # ── Modèle ML : Re-scoring via Modèle Déployé ─────────────────────────
    import joblib
    import pandas as pd
    try:
        model_path = Path("d:/docaivancity/PGE3/PraticalML/color_trend/best_trend_model.joblib")
        if not model_path.exists(): model_path = Path("best_trend_model.joblib")
        
        model = joblib.load(model_path)
        
        records = []
        for c in clustered:
            records.append({
                "r": c["r"], "g": c["g"], "b": c["b"],
                "h": c["hsl"]["h"], "s": c["hsl"]["s"], "l": c["hsl"]["l"],
                "initial_score": c["initial_score"],
                "family": c["family"]
            })
        
        df_pred = pd.DataFrame(records)
        probs = model.predict_proba(df_pred)[:, 1] # Probabilité de la classe 1 (is_trend)
        
        for c, prob in zip(clustered, probs):
            c["ml_score"] = round(float(prob) * 100, 1)
            # Pondération : 80% l'avis du Modèle + 20% la Fréquence Brute (Scraping)
            c["score"] = round(c["ml_score"] * 0.8 + c["initial_score"] * 0.2, 1)
            
        # Re-trier par le score final
        clustered.sort(key=lambda x: x["score"], reverse=True)
        # Recalculer le rang officiel
        for rank, c in enumerate(clustered, 1):
            c["rank"] = rank
            
        print("  🧠 Score Modèle ML appliqué avec succès.")
    except Exception as e:
        print(f"  ⚠️  Erreur Modèle ML ({e}) -> Utilisation algorithme baseline.")
        for c in clustered:
            c["score"] = c["initial_score"]
            c["ml_score"] = 0.0

    print(f"  ✅ {len(clustered)} clusters → sélection top {top_n}")
    top_colors = []
    for c in clustered[:top_n]:
        top_colors.append({
            "rank":      c["rank"],
            "hex":       c["hex"],
            "name":      c["name"],
            "family":    c["family"],
            "score":     c["score"],
            "ml_score":  c.get("ml_score", 0.0),
            "initial_score": c.get("initial_score", c["score"]),
            "pin_count": c["pin_count"],
            "rgb":       [c["r"], c["g"], c["b"]],
            "hsl":       c["hsl"],
        })

    # ── Distribution par famille ───────────────────────────────────────────
    family_scores: dict[str, float] = defaultdict(float)
    for c in clustered:
        family_scores[c["family"]] += c["raw_score"]

    total_family_score = sum(family_scores.values()) or 1.0
    color_families = {
        family: {
            "total_score": round(score, 2),
            "percentage": round((score / total_family_score) * 100, 1),
        }
        for family, score in sorted(family_scores.items(), key=lambda x: -x[1])
    }

    conn.close()

    return {
        "generated_at":   datetime.now(timezone.utc).isoformat(),
        "filters": {
            "category": category_filter,
            "keyword":  keyword_filter,
        },
        "stats": {
            "total_pins":       meta["total_pins"],
            "total_keywords":   meta["total_keywords"],
            "total_categories": meta["total_categories"],
            "first_scrape":     meta["first_scrape"],
            "last_scrape":      meta["last_scrape"],
            "total_clustered":  len(clustered),
        },
        "keywords":      keywords,
        "categories":    categories,
        "top_colors":    top_colors,
        "color_families": color_families,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Point d'entrée principal
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pinterest Color Trend Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--db",       default="colors.db",
                        help="Chemin de la base SQLite")
    parser.add_argument("--output",   default="results.json",
                        help="Fichier JSON de sortie")
    parser.add_argument("--category", default=None,
                        help="Filtrer par catégorie")
    parser.add_argument("--keyword",  default=None,
                        help="Filtrer par mot-clé")
    parser.add_argument("--top",      type=int, default=15,
                        help="Nombre de couleurs top")
    args = parser.parse_args()

    db_path = Path(args.db)
    output_path = Path(args.output)

    print("=" * 60)
    print("📊  Pinterest Color Trend Analyzer")
    print("=" * 60)
    print(f"  Base DB  : {db_path.resolve()}")
    print(f"  Sortie   : {output_path.resolve()}")
    print(f"  Catégorie: {args.category or 'Toutes'}")
    print(f"  Mot-clé  : {args.keyword or 'Tous'}")
    print(f"  Top N    : {args.top}")
    print("-" * 60)

    if not db_path.exists():
        print(f"❌ Base de données non trouvée: {db_path}")
        print("   Lancez d'abord: python scraper.py --mock --limit 100")
        return

    print("\n🔄 Analyse en cours...")
    results = analyze(str(db_path), args.category, args.keyword, args.top)

    # Export JSON
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Rapport console
    print(f"\n✅ Résultats exportés → {output_path}")
    print(f"\n📊 Résumé:")
    print(f"   Pins analysés    : {results['stats']['total_pins']}")
    print(f"   Keywords          : {', '.join(results['keywords'][:5])}")
    print(f"   Catégories        : {', '.join(results['categories'][:5])}")
    print(f"\n🎨 Top 5 couleurs tendance:")
    for c in results["top_colors"][:5]:
        bar = "█" * int(c["score"] / 10)
        print(f"   #{c['rank']:2d}  {c['hex']}  {c['name']:20s}  {c['family']:15s}  Score: {c['score']:5.1f}  {bar}")

    print(f"\n🏠 Familles de couleurs:")
    for family, data in list(results["color_families"].items())[:6]:
        bar = "█" * int(data["percentage"] / 5)
        print(f"   {family:18s}  {data['percentage']:5.1f}%  {bar}")

    print("\n🚀 Prochaine étape: cd dashboard && npm run dev")


if __name__ == "__main__":
    main()
