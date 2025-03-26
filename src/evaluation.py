from sklearn.model_selection import train_test_split

def precision_at_k(recommendations, ground_truth, k):
    precisions = []

    for lead, recommended in recommendations.items():
        if lead not in ground_truth:
            continue
        
        relevant = {ground_truth.get(lead)} # Conjunto com 1 elemento
        top_k = set(recommended[:k]) # Captura as top-k de recomendações

        if relevant and relevant != {None}: # Evita erros caso o lead não esteja no ground_truth
            precisions.append(len(top_k & relevant) / k)

    return sum(precisions) / len(precisions) if precisions else 0

"""
NOTE: Avalia a precisão do modelo usando Precision@K.
"""
def evaluate_model(recommendations_final, matches_final, k=5):
    # TODO: Analisar do porquê esse `train_data` e `test_data` não estão sendo utilizados.
    train_data, test_data = train_test_split(recommendations_final, test_size=0.2, random_state=42)
    
    recommendations = {
        lead: list(recommendations_final.loc[lead].index[:k])
        for lead in recommendations_final.index
    }
    
    ground_truth = matches_final.idxmax(axis=1).to_dict()

    precision_5 = precision_at_k(recommendations, ground_truth, k)
    return precision_5
