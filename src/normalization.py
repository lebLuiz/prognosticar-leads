"""
NOTE: Normalizando as matrizes de similaridade
"""
def normalize_matrices(matches_cosine, matches_fuzzy):
    cosine_scores = (matches_cosine - matches_cosine.min().min()) / (matches_cosine.max().max() - matches_cosine.min().min())
    fuzzy_scores = (matches_fuzzy - matches_fuzzy.min().min()) / (matches_fuzzy.max().max() - matches_fuzzy.min().min())

    return cosine_scores, fuzzy_scores