import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import seaborn as sns
import matplotlib.pyplot as plt

"""### 1. Análise e manipulação dos dados"""

data_clientes_empresa = pd.read_csv('data/DataSetCustomers.csv', sep=';')
data_leads = pd.read_csv('data/DataSetLeads.csv', sep=';')

data_clientes_empresa.head()

data_leads.head()

"""### Criando as colunas de características para Similaridade de Coseno"""

data_clientes_empresa["Features"] = (
    data_clientes_empresa["Department"].fillna("").astype(str) + "|" +
    data_clientes_empresa["Main Products"].fillna("").astype(str) + "|" +
    data_clientes_empresa["Platforms"].fillna("").astype(str)
).str.lower()

data_leads["Features"] = (
    data_leads["Interests"].fillna("").astype(str) + "|" +
    data_leads["Purchasing behavior"].fillna("").astype(str) + "|" +
    data_leads["Consumption history"].fillna("").astype(str) + "|" +
    data_leads["Platforms"].fillna("").astype(str)
).str.lower()

"""### Aplicando TF-IDF e Cosine Similarity"""

vectorizer = TfidfVectorizer()
clientes_matrix = vectorizer.fit_transform(data_clientes_empresa["Features"])
leads_matrix = vectorizer.transform(data_leads["Features"])
similarity_matrix = cosine_similarity(leads_matrix, clientes_matrix)

"""### Criando DataFrame com os scores de similaridade"""

matches_cosine = pd.DataFrame(similarity_matrix, index=data_leads["Name"], columns=data_clientes_empresa["Company"])

"""### Criando a Matriz de Similaridade Baseada no Público-Alvo (Fuzzy Matching)"""

def classify_age(age):
    if age >= 0 and age <= 12:
        return "Crianças"
    elif age > 12 and age <= 18:
        return "Adolescentes"
    elif age > 18 and age <= 25:
        return "Jovens"
    elif age >= 19 and age <= 60:
        return "Adultos"
    else:
        return "Idosos"

def fuzzy_match(lead_age, lead_gender, target_audience):
    audience_categories = target_audience.split(", ")

    # Idade do lead corresponde ao público-alvo da empresa?
    age_category = classify_age(lead_age)
    age_match = 1 if age_category in audience_categories else 0

    # Gênero do lead está no público-alvo?
    gender_category = "Homens" if lead_gender == "Masculino" else "Mulheres"
    gender_match = 1 if gender_category in audience_categories else 0

    # Outras categorias gerais (Empreendedores, Trabalhadores, Empresários etc.)
    general_match = 1 if any(cat in audience_categories for cat in ["Empreendedores", "Trabalhadores", "Empresários", "Famílias"]) and lead_age >= 18 else 0

    # Score final para o público-alvo (Média dos critérios)
    return (age_match + gender_match + general_match) / 3

"""### Função para classificar leads conforme faixa etária e gênero"""

def classify_lead(age, gender):
    categories = set()

    if 0 <= age <= 12:
        categories.add("Crianças")
    if 13 <= age <= 18:
        categories.add("Adolescentes")
    if 19 <= age <= 25:
        categories.add("Jovens")
    if 19 <= age <= 60:
        categories.add("Adultos")
    if age > 60:
        categories.add("Idosos")

    if gender == 0:
        categories.add("Mulheres")
    elif gender == 1:
        categories.add("Homens")

    # Classificações gerais para adultos
    if age >= 18:
        categories.update(["Empreendedores", "Trabalhadores", "Empresários", "Famílias"])

    return categories

"""### Criando a Matriz de Fuzzy Matching"""

fuzzy_matrix = np.zeros((len(data_leads), len(data_clientes_empresa)))

for i, lead in data_leads.iterrows():
    for j, empresa in data_clientes_empresa.iterrows():
        fuzzy_matrix[i, j] = fuzzy_match(lead["Age"], lead["Gender"], empresa["Target Audience"])

"""### Criando DataFrame para Fuzzy Matching"""

matches_fuzzy = pd.DataFrame(fuzzy_matrix, index=data_leads["Name"], columns=data_clientes_empresa["Company"])

"""### Normalizando as Matrizes de Similaridade"""

cosine_scores = (matches_cosine - matches_cosine.min().min()) / (matches_cosine.max().max() - matches_cosine.min().min())
fuzzy_scores = (matches_fuzzy - matches_fuzzy.min().min()) / (matches_fuzzy.max().max() - matches_fuzzy.min().min())

"""### Ajustando Pesos e Criando a Matriz Final de Matching"""

peso_cosine = 0.5
peso_fuzzy = 0.5
final_scores = (peso_cosine * cosine_scores) + (peso_fuzzy * fuzzy_scores)

"""### Criando o DataFrame com os resultados finais"""

matches_final = pd.DataFrame(final_scores, index=data_leads["Name"], columns=data_clientes_empresa["Company"])

"""### Ordenar as recomendações de "Match"
"""

recomendacoes_final = matches_final.apply(lambda x: x.sort_values(ascending=False), axis=1)

"""## Criar um Gráfico de Calor (Heatmap)"""

plt.figure(figsize=(32, 18))
sns.heatmap(
    recomendacoes_final,
    cmap="coolwarm",
    annot=True,
    fmt=".3f",
    linewidths=0.5,
    linecolor="black"
)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.title("Heatmap de Similaridade Entre Leads e Empresas")
plt.show()

"""## Extraindo para CSV os resultados

### OBS: Não é necessário executar esse comando, a menos que queira realmente extrair os resultados em CSV
"""

recomendacoes_final.to_csv("data/Resultados.csv", index=False, sep=";")
print("Arquivo 'Resultados.csv' salvo com sucesso!")

"""## Acurácia"""

from sklearn.model_selection import train_test_split

# 80% treinamento e 20% teste
train_data, test_data = train_test_split(recomendacoes_final, test_size=0.2, random_state=42)

def precision_at_k(recommendations, ground_truth, k):
    precisions = []

    for lead, recommended in recommendations.items():
        relevant = {ground_truth.get(lead)}  # Conjunto com 1 elemento
        top_k = set(recommended[:k])  # Captura as top-k de recomendações

        if relevant and relevant != {None}:  # Evita erros caso o lead não esteja no ground_truth
            precisions.append(len(top_k & relevant) / k)

    return sum(precisions) / len(precisions) if precisions else 0

"""Pegando o top-k (exemplo: k=5) para cada lead"""

k = 5
recommendations = {
    lead: list(recomendacoes_final.loc[lead].index[:k])  # Pega as top-k empresas
    for lead in recomendacoes_final.index
}

ground_truth = matches_final.idxmax(axis=1).to_dict()

"""Criar um dicionário com a empresa real associada a cada lead"""

# Calculando Precision@5
precision_5 = precision_at_k(recommendations, ground_truth, k=5)
print(f"Precision@5: {precision_5:.3f}")