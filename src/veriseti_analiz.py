import os
import pandas as pd
import re
from collections import defaultdict

def veri_seti_analizi_yap():
    # Buraya elinizdeki .xlsx dosyasının tam adını yazın
    excel_yolu = "../data/anonim_eslestirme.xlsx" 
    
    if not os.path.exists(excel_yolu):
        print(f"❌ Hata: {excel_yolu} bulunamadı. Lütfen dosya yolunu ve adını kontrol edin.")
        return

    kimlik_sozlugu = defaultdict(list)
    
    try:
        print("📁 Excel dosyası okunuyor...")
        # CSV yerine Excel okuyoruz (read_excel)
        df = pd.read_excel(excel_yolu, header=None)
    except ImportError:
        print("❌ Hata: 'openpyxl' kütüphanesi eksik. Lütfen 'pip install openpyxl' komutunu çalıştırın.")
        return
    except Exception as e:
        print(f"❌ Excel okuma hatası: {e}")
        return

    # Verileri temizle ve sözlüğe at
    for _, row in df.iterrows():
        # Satırların boş (NaN) gelme ihtimaline karşı kontrol ekliyoruz
        raw_text = str(row[0]) if pd.notna(row[0]) else ""
        im_id = str(row[1]).strip() if len(row) > 1 and pd.notna(row[1]) else ""
        
        # İsmi temizle
        clean_name = re.sub(r"[\[\]'\\n\s\"]", "", raw_text)
        clean_name = clean_name.replace(",", "").strip()
        
        if im_id and clean_name:
            # Aynı isme/ID'ye sahip resimleri grupluyoruz
            kimlik_sozlugu[clean_name].append(im_id)

    # İstatistikleri hesapla
    toplam_kisi = len(kimlik_sozlugu)
    birden_fazla_resmi_olanlar = {kisi: resimler for kisi, resimler in kimlik_sozlugu.items() if len(resimler) > 1}
    
    print("\n" + "="*50)
    print("📊 EĞİTİM VERİ SETİ ANALİZ RAPORU")
    print("="*50)
    print(f"Toplam Tekil Kişi Sayısı: {toplam_kisi}")
    print(f"Birden Fazla Röntgeni Olan Kişi Sayısı: {len(birden_fazla_resmi_olanlar)}")
    print("-" * 50)
    
    if len(birden_fazla_resmi_olanlar) > 0:
        print("✅ Model Eğitimi İçin Kullanılabilecek Eşleşen Çiftler:")
        sayac = 1
        for kisi, resimler in birden_fazla_resmi_olanlar.items():
            print(f"  {sayac}. Kimlik: {kisi} -> Resimler: {resimler}")
            sayac += 1
            if sayac > 15: # İlk 15'i göster
                print("  ... ve devamı.")
                break
    else:
        print("⚠️ Uyarı: Model eğitimi (Siamese Network) yapabilmek için")
        print("aynı kişiye ait farklı röntgenlere (eşleşen çiftlere) ihtiyacımız var.")

if __name__ == "__main__":
    veri_seti_analizi_yap()