"""Shared utilities for the Part 3 notebooks — Next-Best-Offer with small models.

Everything here is walked through step by step in notebook 01. The other
notebooks import from this file so they stay focused on their own topic.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch

SEED = 42

# ── The product catalog ──────────────────────────────────────────────
# Deliberately quirky product names + marketing copy that does NOT reuse
# the customers' vocabulary. The profile→offer link is a BUSINESS RULE,
# not something a generic model can guess from word overlap. That gap is
# the whole reason we finetune.
CATALOG = {
    "AURORA": "Aurora Card — cashback boosted after 10pm and on digital subscriptions, instant virtual card.",
    "WANDER": "Wanderlust Miles — zero foreign-exchange fees, airport lounge passes, trip-delay cover.",
    "GREEN": "GreenNest Savings — interest rate climbs with your verified low-carbon footprint.",
    "FIRST": "FirstStep Account — no monthly fee, salary two days early, built-in budgeting coach.",
    "ACORN": "LittleAcorn Fund — long-horizon junior investment plan with automatic birthday top-ups.",
    "KEYSTONE": "Keystone Mortgage — first-property loan with a 12-month rate lock and family guarantor option.",
    "HARVEST": "Harvest Annuity — guaranteed monthly income for life, capital protection floor.",
    "STOREFRONT": "Storefront Flex — revolving working-capital line that follows your card-terminal volume.",
    "SUMMIT": "Summit Wealth — discretionary portfolio management from 100k, quarterly strategy calls.",
    "HARBOUR": "SafeHarbour Cover — income protection that pays out from day one of a dry spell.",
    "VELOCITY": "Velocity Auto Loan — 24-hour approval, rate discount for low-emission vehicles.",
    "NESTEGG": "Nest Egg Builder — every card payment rounded up and swept into an index tracker.",
}

# ── Personas: taste profile + typical context, mapped to their offer ──
PERSONAS = {
    "night-owl gamer": {
        "offer": "AURORA",
        "tastes": ["streams e-sports past midnight", "pays for four game subscriptions",
                   "orders delivery food more than groceries", "buys hardware on launch day"],
        "contexts": ["just upgraded to fibre internet", "complained about subscription price hikes",
                     "asked about virtual cards for online stores"],
    },
    "frequent traveller": {
        "offer": "WANDER",
        "tastes": ["hunts cheap flights every weekend", "pays in three currencies a month",
                   "collects passport stamps not furniture", "books hostels and boutique hotels alike"],
        "contexts": ["salary paid, booked two trips the same day", "got charged conversion fees again",
                     "asked about travel insurance last month"],
    },
    "eco-conscious saver": {
        "offer": "GREEN",
        "tastes": ["cycles to work rain or shine", "buys second-hand first",
                   "tracks their carbon footprint in an app", "shops at package-free stores"],
        "contexts": ["asked whether deposits fund fossil projects", "switched to a green energy provider",
                     "sold their car this spring"],
    },
    "student first job": {
        "offer": "FIRST",
        "tastes": ["splits rent with two flatmates", "lives on meal deals and playlists",
                   "checks their balance before every night out", "saves screenshots of budgeting tips"],
        "contexts": ["received their first salary ever", "asked how overdrafts work",
                     "moved to the city for a graduate role"],
    },
    "new parent": {
        "offer": "ACORN",
        "tastes": ["browses prams at 3am feeds", "photographs everything the baby does",
                   "swapped concerts for picnics", "reads about child development"],
        "contexts": ["announced a newborn to update beneficiaries", "grandparents asked how to gift money",
                     "started a college-cost spreadsheet"],
    },
    "first-home buyer": {
        "offer": "KEYSTONE",
        "tastes": ["spends evenings on property portals", "knows the price per square metre of every district",
                   "visits show homes for fun", "argues about kitchen layouts"],
        "contexts": ["asked for a proof-of-funds letter", "saving rate doubled in six months",
                     "attended a home-buyer webinar"],
    },
    "recent retiree": {
        "offer": "HARVEST",
        "tastes": ["volunteers at the community garden", "takes long off-season trips",
                   "spoils the grandchildren on Sundays", "finally reads the unread bookshelf"],
        "contexts": ["pension lump sum just arrived", "asked how long savings will last",
                     "closed their commuter season ticket"],
    },
    "market-stall owner": {
        "offer": "STOREFRONT",
        "tastes": ["knows every regular customer by name", "wakes at five for the wholesale market",
                   "does the bookkeeping on Sunday nights", "dreams of a second stall"],
        "contexts": ["card-terminal takings jumped 40 percent", "asked about bridging stock purchases",
                     "supplier now demands upfront payment"],
    },
    "senior consultant": {
        "offer": "SUMMIT",
        "tastes": ["collects vintage watches", "skis two weeks a year",
                   "reads annual reports on the train", "donates to the alumni fund"],
        "contexts": ["bonus season landed six figures in the account", "asked about tax-efficient investing",
                     "mentioned an inheritance is coming"],
    },
    "freelance designer": {
        "offer": "HARBOUR",
        "tastes": ["works from a different café each day", "income arrives in feast-or-famine waves",
                   "juggles five client projects", "guards their calendar fiercely"],
        "contexts": ["two invoices paid late this quarter", "asked what happens if they get sick",
                     "biggest client paused the contract"],
    },
    "suburban commuter": {
        "offer": "VELOCITY",
        "tastes": ["listens to audiobooks in traffic", "compares fuel prices by habit",
                   "weekend trips to the DIY store", "coaches the kids' football team"],
        "contexts": ["current car failed its inspection", "test-drove an electric SUV",
                     "asked about monthly costs of leasing versus buying"],
    },
    "young professional saver": {
        "offer": "NESTEGG",
        "tastes": ["meal-preps every Sunday", "runs a no-spend challenge with friends",
                   "reads personal-finance newsletters", "celebrates small milestones"],
        "contexts": ["asked how to start investing with small amounts", "salary raise of 8 percent",
                     "moved spare cash out of the current account"],
    },
}

FILLER = [
    "prefers the mobile app over branch visits",
    "has been a customer for a few years",
    "usually replies to messages in the evening",
    "recently updated their contact details",
    "opted in to product news",
    "pays their bills on time",
]

CHURN_CONTEXTS = [
    "asked how to close an account",
    "mentioned a competitor's welcome bonus",
    "left a one-star app review about fees",
]


def profile_text(persona: str, rng: random.Random) -> tuple[str, str, int]:
    """Build one client's profile text. Returns (text, offer, churn_flag)."""
    p = PERSONAS[persona]
    tastes = rng.sample(p["tastes"], 3)
    context = rng.choice(p["contexts"])
    filler = rng.sample(FILLER, 2)
    churn = int(rng.random() < 0.15)
    if churn:
        filler[0] = rng.choice(CHURN_CONTEXTS)
    parts = tastes + [context] + filler
    rng.shuffle(parts)
    return "Client: " + "; ".join(parts) + ".", p["offer"], churn


def make_clients(n: int = 600, seed: int = SEED) -> pd.DataFrame:
    """Generate a synthetic client base, roughly balanced across personas."""
    rng = random.Random(seed)
    rows = []
    personas = list(PERSONAS)
    for i in range(n):
        persona = personas[i % len(personas)]
        text, offer, churn = profile_text(persona, rng)
        rows.append({"client_id": f"C{i:04d}", "persona": persona,
                     "profile": text, "best_offer": offer, "churn": churn})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ── Encoding helpers (transformers + mean pooling) ───────────────────

def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


@torch.no_grad()
def encode(texts, model, tokenizer, batch_size: int = 64, normalize: bool = True):
    """Embed a list of texts. Returns a (n, dim) numpy array."""
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(list(texts[i:i + batch_size]), padding=True,
                          truncation=True, max_length=128, return_tensors="pt")
        emb = mean_pool(model(**batch).last_hidden_state, batch["attention_mask"])
        if normalize:
            emb = torch.nn.functional.normalize(emb, dim=-1)
        out.append(emb.cpu())
    return torch.cat(out).numpy()


def recall_at_k(client_emb, offer_emb, true_idx, k: int = 1) -> float:
    """Share of clients whose true offer ranks in the top-k by cosine."""
    sims = client_emb @ offer_emb.T           # embeddings are normalized
    topk = np.argsort(-sims, axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(true_idx, topk)]))


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
