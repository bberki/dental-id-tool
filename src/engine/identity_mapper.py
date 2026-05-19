import os
import pandas as pd
import re
import glob
from collections import defaultdict

class DentalIdentityMapper:
    def __init__(self):
        # Nereden çalıştırılırsa çalıştırılsın 'data' klasörünü otomatik bul
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        data_dir = os.path.join(base_dir, 'data')
        
        # data klasöründeki excel veya csv'yi otomatik seç
        olasi_dosyalar = glob.glob(os.path.join(data_dir, "*.xlsx")) + glob.glob(os.path.join(data_dir, "*.csv"))
        
        self.excel_path = olasi_dosyalar[0] if olasi_dosyalar else ""
        
        self.image_to_person = {}
        self.person_to_images = defaultdict(list)
        self._parse_mapping_file()

    def _parse_mapping_file(self):
        if not self.excel_path or not os.path.exists(self.excel_path):
            print("❌ Hata: 'data' klasöründe anonimleştirme haritası (.xlsx veya .csv) bulunamadı!")
            return
            
        try:
            if self.excel_path.lower().endswith('.csv'):
                df = pd.read_csv(self.excel_path, header=None)
            else:
                df = pd.read_excel(self.excel_path, header=None)
                
            for _, row in df.iterrows():
                if pd.isna(row[0]) or pd.isna(row[1]):
                    continue
                    
                raw_text = str(row[0])
                im_id = str(row[1]).strip()
                
                clean_name = re.sub(r"[\[\]'\\n\s\"]", "", raw_text).replace(",", "").strip()
                
                if im_id and clean_name:
                    self.image_to_person[im_id] = clean_name
                    if im_id not in self.person_to_images[clean_name]:
                        self.person_to_images[clean_name].append(im_id)
                        
            print(f"✅ Harita Yüklendi: {self.excel_path.split(os.sep)[-1]} üzerinden veriler çekildi.")
        except Exception as e:
            print(f"⚠️ Harita okunurken hata oluştu: {e}")

    def get_person_by_image(self, image_name: str) -> str:
        sadece_ad = os.path.splitext(os.path.basename(image_name))[0]
        if sadece_ad.isdigit():
            sadece_ad = f"im{int(sadece_ad):03d}"
        return self.image_to_person.get(sadece_ad, self.image_to_person.get(f"{sadece_ad}-01", "Bilinmeyen_Grup"))

    def get_all_multi_image_patients(self) -> dict:
        return {kisi: resimler for kisi, resimler in self.person_to_images.items() if len(resimler) > 1}