
"""
NOTE: Combina as matrizes normalizadas para gerar a matriz final de recomendações.
"""
def generate_recommendations(cosine_scores, fuzzy_scores, peso_cosine=0.5, peso_fuzzy=0.5):
    # Ajustando Pesos e Criando a Matriz Final de Matching
    final_scores = (peso_cosine * cosine_scores) + (peso_fuzzy * fuzzy_scores)

    # Ordenar as recomendações de "Match"
    return final_scores.apply(lambda x: x.sort_values(ascending=False), axis=1)
