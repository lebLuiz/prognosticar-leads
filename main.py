from src.data_loader import load_data
from src.feature_engineering import create_features
from src.similarity import calculate_similarity
from src.fuzzy_matching import calculate_fuzzy_matching
from src.normalization import normalize_matrices
from src.recommendation import generate_recommendations
from src.evaluation import evaluate_model
from src.visualization import generate_heatmap

if __name__ == "__main__":
    # Carregar os dados
    data_clientes_empresa, data_leads = load_data()

    # Criar features
    data_clientes_empresa, data_leads = create_features(data_clientes_empresa, data_leads)

    # Calcular similaridades
    matches_cosine = calculate_similarity(data_clientes_empresa, data_leads)
    matches_fuzzy = calculate_fuzzy_matching(data_clientes_empresa, data_leads)

    # Normalizar matrizes
    cosine_scores, fuzzy_scores = normalize_matrices(matches_cosine, matches_fuzzy)

    # Gerar recomendações
    recommendations_final = generate_recommendations(cosine_scores, fuzzy_scores)

    # Avaliação do modelo
    precision_5 = evaluate_model(recommendations_final, matches_cosine)
    print(f"Precision@5: {precision_5:.3f}")

    # Gerar visualização
    generate_heatmap(recommendations_final)
