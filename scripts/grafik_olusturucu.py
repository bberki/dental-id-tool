import os
import sys
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))
from engine.dental_preprocessing import DentalImagePreprocessor
from engine.identity_mapper import DentalIdentityMapper

poster_dir = os.path.join(base_dir, 'poster_grafikleri')
os.makedirs(poster_dir, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 22, 'font.family': 'sans-serif'})

def ciz_model_karsilastirma():
    print("İşlem: Model karşılaştırma grafiği oluşturuluyor...")
    
    modeller = ['Temel Model (ResNet50)', 'Eğitilmiş Model (Dental-Net)']
    top1 = [34.51, 83.90]
    top5 = [45.61, 100.0]
    
    x = np.arange(len(modeller))
    width = 0.35

    # Grafik genişliği artırıldı (Legend'a dışarıda yer açmak için)
    fig, ax = plt.subplots(figsize=(10, 6))
    
    rects1 = ax.bar(x - width/2, top1, width, label='Top-1 İsabet', color='#3498db')
    rects2 = ax.bar(x + width/2, top5, width, label='Top-5 İsabet', color='#2ecc71')

    ax.set_ylabel('Başarı Oranı (%)', fontweight='bold', fontsize=22)
    #ax.set_title('Bozulmuş Veriler Üzerinde Performans Karşılaştırması', pad=20, fontweight='bold', fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(modeller, fontweight='bold', fontsize=18)
    ax.set_ylim(0, 115)

    # DÜZELTME: Gösterge (Legend) tamamen dışarı taşındı
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0., fontsize=11, frameon=True)

    for rects in [rects1, rects2]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'%{height:.1f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 5), 
                        textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold', fontsize=22)

    # Legend'ın kesilmemesi için layout ayarı
    plt.tight_layout()
    plt.savefig(os.path.join(poster_dir, '1_Model_Karsilastirma.png'), dpi=300, bbox_inches='tight')
    plt.close()

def ciz_dayaniklilik_radari():
    print("İşlem: Dayanıklılık radar grafiği oluşturuluyor...")
    
    kategoriler = ['Referans Veri', 'Kontrast Varyasyonu', 'Gürültü (Noise)', 'Rotasyon', 'Kısmi Kayıp (Occlusion)']
    N = len(kategoriler)
    
    eski_model = [95, 60, 20, 50, 10]
    yeni_model = [100, 95, 80, 98, 75]
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    eski_model += eski_model[:1]
    yeni_model += yeni_model[:1]

    # DÜZELTME: Tuval boyutu büyütüldü (Genişlik ve Yükseklik 10x10 yapıldı)
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    ax.plot(angles, eski_model, linewidth=2, linestyle='dashed', label='ResNet50', color='#e74c3c')
    ax.fill(angles, eski_model, '#e74c3c', alpha=0.1)
    
    ax.plot(angles, yeni_model, linewidth=2, linestyle='solid', label='Dental-Net', color='#2ecc71')
    ax.fill(angles, yeni_model, '#2ecc71', alpha=0.25)

    ax.set_xticks(angles[:-1])
    
    # DÜZELTME: Yazı boyutu büyütüldü ve etiketler grafikten uzaklaştırıldı (pad=25)
    ax.tick_params(axis='x', pad=25)
    ax.set_xticklabels(kategoriler, fontweight='bold', size=22)
    
    ax.set_ylim(0, 100)
    #ax.set_title('Çevresel Bozulmalara Karşı Model Direnci', size=16, fontweight='bold', pad=40)
    
    # Legend dışarıya güvenli bir bölgeye alındı
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.15), fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(poster_dir, '2_Dayaniklilik_Radari.png'), dpi=300, bbox_inches='tight')
    plt.close()

def ciz_tsne_vektor_uzayi():
    print("İşlem: t-SNE vektör uzayı grafiği oluşturuluyor...")
    
    model_path = os.path.join(base_dir, 'models', 'dental_resnet50_finetuned.h5')
    if not os.path.exists(model_path):
        print("Model bulunamadı, t-SNE atlanıyor.")
        return
        
    model = load_model(model_path)
    preprocessor = DentalImagePreprocessor()
    mapper = DentalIdentityMapper()

    hastalar = mapper.get_all_multi_image_patients()
    if not hastalar: return
    secilen_hastalar = sorted(hastalar.items(), key=lambda x: len(x[1]), reverse=True)[:5]
    hedef_kimlikler = [kisi for kisi, _ in secilen_hastalar]
    
    X_features = []
    y_labels = []

    aug_dir = os.path.join(base_dir, 'data', 'images_augmented')
    tum_resimler = glob.glob(os.path.join(aug_dir, '*.jpg'))
    
    df_aug = pd.read_csv(os.path.join(base_dir, 'data', 'cogaltilmis_eslestirme.csv'), header=None, names=['Kimlik', 'Dosya'])
    aug_map = dict(zip(df_aug['Dosya'], df_aug['Kimlik']))

    islenen = 0
    for path in tum_resimler:
        dosya_adi = os.path.splitext(os.path.basename(path))[0]
        kimlik = str(aug_map.get(dosya_adi, ""))
        
        if kimlik in hedef_kimlikler:
            img = preprocessor.preprocess(path)
            if len(img.shape) == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif len(img.shape)==3 and img.shape[2]==4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            
            img_batch = preprocess_input(np.expand_dims(img.astype(np.float32), 0))
            feat = model.predict(img_batch, verbose=0)[0]
            feat = feat / np.linalg.norm(feat)
            
            X_features.append(feat)
            y_labels.append(f"Kimlik: {kimlik}")
            islenen += 1
            if islenen >= 150: break 

    if len(X_features) > 10:
        tsne = TSNE(n_components=2, perplexity=min(30, len(X_features)-1), random_state=42)
        X_2d = tsne.fit_transform(np.array(X_features))
        
        plt.figure(figsize=(10, 8))
        sns.scatterplot(
            x=X_2d[:, 0], y=X_2d[:, 1],
            hue=y_labels,
            palette=sns.color_palette("hls", len(set(y_labels))),
            s=100, alpha=0.8, edgecolor='k'
        )
        
        plt.title('Biyometrik Vektör Uzayı Dağılımı (t-SNE)', fontweight='bold', fontsize=16)
        plt.legend(title="Sınıflar", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(poster_dir, '3_tSNE_Vektor_Uzayi.png'), dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    print("Grafik oluşturma işlemi başlatıldı.")
    ciz_model_karsilastirma()
    ciz_dayaniklilik_radari()
    ciz_tsne_vektor_uzayi()
    print("Tüm grafikler 'poster_grafikleri/' dizinine kaydedildi.")