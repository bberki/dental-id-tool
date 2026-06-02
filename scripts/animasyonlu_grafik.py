import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Proje kök dizini ve çıktı klasörü ayarları
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
poster_dir = os.path.join(base_dir, 'poster_grafikleri')
os.makedirs(poster_dir, exist_ok=True)

# Senin belirlediğin akademik stil ve BÜYÜK FONT ayarları
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 22, 'font.family': 'sans-serif'})

# ---------------------------------------------------------
# 1. MODEL KARŞILAŞTIRMA GRAFİĞİ ANİMASYONU VE PNG ÇIKTISI
# ---------------------------------------------------------
def animasyon_model_karsilastirma_gif():
    print("🎬 Sütun grafiği GIF'i ve PNG'si oluşturuluyor (Lütfen bekleyin)...")
    
    modeller = ['Temel Model\n(ResNet50)', 'Eğitilmiş Model\n(Dental-Net)']
    top1_hedef = [34.51, 83.90]
    top5_hedef = [45.61, 100.0]
    
    x = np.arange(len(modeller))
    width = 0.35
    total_frames = 45 

    # Tuval genişletildi
    fig, ax = plt.subplots(figsize=(14, 8)) 
    
    # KESİN ÇÖZÜM: Grafiği sola it, sağda %35'lik boşluk bırak (Legend için)
    plt.subplots_adjust(left=0.1, right=0.65, top=0.85, bottom=0.15)

    def update(frame):
        ax.clear()
        oran = (frame + 1) / total_frames
        current_top1 = [h * oran for h in top1_hedef]
        current_top5 = [h * oran for h in top5_hedef]
        
        rects1 = ax.bar(x - width/2, current_top1, width, label='Top-1 İsabet', color='#3498db')
        rects2 = ax.bar(x + width/2, current_top5, width, label='Top-5 İsabet', color='#2ecc71')

        ax.set_ylabel('Başarı Oranı (%)', fontweight='bold', fontsize=22)
        ax.set_title('Bozulmuş Veriler Üzerinde\nPerformans Karşılaştırması', pad=30, fontweight='bold', fontsize=24)
        ax.set_xticks(x)
        ax.set_xticklabels(modeller, fontweight='bold', fontsize=18)
        ax.set_ylim(0, 115)
        
        # Legend dışarıda, ancak sağdaki ayırdığımız o boşluğa tam oturacak
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., fontsize=18, frameon=True)

        for rects, hedefler in zip([rects1, rects2], [top1_hedef, top5_hedef]):
            for idx, rect in enumerate(rects):
                current_height = rect.get_height()
                deger = hedefler[idx] * oran
                ax.annotate(f'%{deger:.1f}',
                            xy=(rect.get_x() + rect.get_width() / 2, current_height),
                            xytext=(0, 5), 
                            textcoords="offset points",
                            ha='center', va='bottom', fontweight='bold', fontsize=22)

    # GIF Kaydetme
    anim = FuncAnimation(fig, update, frames=total_frames)
    gif_path = os.path.join(poster_dir, '1_Model_Karsilastirma_Animasyon.gif')
    writer = PillowWriter(fps=20)
    anim.save(gif_path, writer=writer, savefig_kwargs={'facecolor': 'white'})
    
    # PNG Kaydetme
    update(total_frames - 1)
    png_path = os.path.join(poster_dir, '1_Model_Karsilastirma_Son.png')
    plt.savefig(png_path, dpi=300, facecolor='white')
    
    plt.close()
    print(f"✅ Sütun Animasyonu (GIF) kaydedildi: {gif_path}")
    print(f"✅ Sütun Statik Çıktısı (PNG) kaydedildi: {png_path}")

# ---------------------------------------------------------
# 2. DAYANIKLILIK RADARI GRAFİĞİ ANİMASYONU VE PNG ÇIKTISI
# ---------------------------------------------------------
def animasyon_dayaniklilik_radari_gif():
    print("🎬 Dayanıklılık radarı GIF'i ve PNG'si oluşturuluyor (Lütfen bekleyin)...")
    
    kategoriler = ['Referans Veri', 'Kontrast\nVaryasyonu', 'Gürültü\n(Noise)', 'Rotasyon', 'Kısmi Kayıp\n(Occlusion)']
    N = len(kategoriler)
    
    eski_hedef = [95, 60, 20, 50, 10]
    yeni_hedef = [100, 95, 80, 98, 75]
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1] 
    
    total_frames = 45 
    fig, ax = plt.subplots(figsize=(15, 11), subplot_kw=dict(polar=True))

    # KESİN ÇÖZÜM: Radarı sola çekip Legend için sağ tarafta devasa bir boşluk bırakıyoruz
    plt.subplots_adjust(left=0.05, right=0.60, top=0.85, bottom=0.15)

    def update_radar(frame):
        ax.clear()
        oran = (frame + 1) / total_frames
        
        current_eski = [val * oran for val in eski_hedef] + [eski_hedef[0] * oran]
        current_yeni = [val * oran for val in yeni_hedef] + [yeni_hedef[0] * oran]
        
        ax.plot(angles, current_eski, linewidth=3, linestyle='dashed', label='Temel Model (ResNet50)', color='#e74c3c')
        ax.fill(angles, current_eski, '#e74c3c', alpha=0.1)
        
        ax.plot(angles, current_yeni, linewidth=3, linestyle='solid', label='Eğitilmiş Model (Dental-Net)', color='#2ecc71')
        ax.fill(angles, current_yeni, '#2ecc71', alpha=0.25)

        ax.set_xticks(angles[:-1])
        ax.tick_params(axis='x', pad=35)
        
        ax.set_xticklabels(kategoriler, fontweight='bold', size=18)
        ax.set_ylim(0, 100)
        ax.set_title('Çevresel Bozulmalara Karşı\nModel Direnci', size=26, fontweight='bold', pad=45)
        
        # Legend sağdaki garantili boş alana oturtulur
        ax.legend(loc='center left', bbox_to_anchor=(1.15, 0.5), fontsize=16)

    # GIF Kaydetme
    anim = FuncAnimation(fig, update_radar, frames=total_frames)
    gif_path = os.path.join(poster_dir, '2_Dayaniklilik_Radari_Animasyon.gif')
    writer = PillowWriter(fps=20)
    anim.save(gif_path, writer=writer, savefig_kwargs={'facecolor': 'white'})
    
    # PNG Kaydetme
    update_radar(total_frames - 1)
    png_path = os.path.join(poster_dir, '2_Dayaniklilik_Radari_Son.png')
    plt.savefig(png_path, dpi=300, facecolor='white')
    
    plt.close()
    print(f"✅ Radar Animasyonu (GIF) kaydedildi: {gif_path}")
    print(f"✅ Radar Statik Çıktısı (PNG) kaydedildi: {png_path}")

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 EKSİKSİZ BÜYÜK FONTLU GIF + PNG SÜRECİ BAŞLADI")
    print("=" * 60)
    
    animasyon_model_karsilastirma_gif()
    animasyon_dayaniklilik_radari_gif()
    
    print("\n🎉 Tüm grafikler başarıyla üretildi!")
    print(f"Çıktı klasörü: {poster_dir}/")
    print("=" * 60)