import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def generar_matriz_confusion(verdaderos_palmera, falsos_background, falsos_palmera, verdaderos_background):
    """
    Genera una matriz de confusión.

    """
    
    matriz = np.array([[verdaderos_palmera, falsos_background],
                       [falsos_palmera, verdaderos_background]])

    plt.figure(figsize=(7, 6))

    ax = sns.heatmap(matriz, 
                     annot=True, 
                     fmt='d',          
                     cmap='Blues',     
                     cbar=False,     
                     linewidths=2,     
                     linecolor='black',
                     xticklabels=['Palmera', 'Background'],
                     yticklabels=['Palmera', 'Background'],
                     annot_kws={"size": 24}) 

    ax.set_ylabel('Real', fontsize=18)
    ax.set_xlabel('Predicción', fontsize=18)

    ax.tick_params(axis='both', which='major', labelsize=16)
    
    plt.tight_layout()

    plt.savefig('matriz_yolo11s.png', dpi=300, bbox_inches='tight')

generar_matriz_confusion(1128 ,94, 127, 0)