import seaborn as sns
import matplotlib.pyplot as plt

"""
NOTE: Gera um heatmap de calor das recomendações finais.
"""
def generate_heatmap(recommendations_final):
    plt.figure(figsize=(32, 18))
    sns.heatmap(
        recommendations_final,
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
