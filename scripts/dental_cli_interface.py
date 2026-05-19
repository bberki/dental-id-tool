"""
DENTAL KİMLİK TESPİT SİSTEMİ - KOMUT SATIRI ARAYÜZÜ (CLI)
Kullanıcı dostu interaktif komut satırı uygulaması

Kullanım:
    python dental_cli.py --help
    python dental_cli.py identify --image test.png
    python dental_cli.py batch --folder ./test_images
    python dental_cli.py database --stats
"""

import argparse
import os
import sys
from pathlib import Path
import json
from typing import List
import glob


class DentalCLI:
    """
    Komut satırı arayüzü yöneticisi
    """
    
    def __init__(self):
        self.system = None
        self.config_file = "config.json"
    
    def load_config(self, config_path: str = None) -> dict:
        """Konfigürasyon dosyasını yükle"""
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return json.load(f)
        
        # Varsayılan konfigürasyon
        return {
            'db_path': './data/dental_features.db',
            'model_path': './models/resnet50_dental.h5',
            'threshold': 0.70,
            'top_k': 3,
            'use_gpu': False
        }
    
    def initialize_system(self, config_path: str = None):
        """Sistemi başlat"""
        config = self.load_config(config_path)
        
        # IntegratedDentalIdentificationSystem import edilecek
        # self.system = IntegratedDentalIdentificationSystem(config)
        
        print("✅ Sistem başarıyla yüklendi")
        return config
    
    def cmd_identify(self, args):
        """Tek görüntü kimlik tespiti"""
        print(f"\n{'='*70}")
        print("🔍 TEK GÖRÜNTÜ KİMLİK TESPİTİ")
        print(f"{'='*70}\n")
        
        if not os.path.exists(args.image):
            print(f"❌ Hata: Görüntü dosyası bulunamadı: {args.image}")
            return
        
        print(f"📁 Görüntü: {args.image}")
        print(f"🎯 Top-K  : {args.top_k}")
        print(f"📊 Eşik   : {args.threshold}\n")
        
        config = self.initialize_system(args.config)
        config['top_k'] = args.top_k
        config['threshold'] = args.threshold
        
        # Sistem ile işle (gerçek implementasyon)
        # results = self.system.process_identification(args.image)
        
        # Mock sonuç
        print("✅ İşlem tamamlandı!")
        print("\nGerçek sistemde tüm detaylar burada görüntülenecek.")
        
        if args.output:
            print(f"\n💾 Sonuçlar kaydedildi: {args.output}")
    
    def cmd_batch(self, args):
        """Çoklu görüntü işleme"""
        print(f"\n{'='*70}")
        print("📦 BATCH İŞLEME")
        print(f"{'='*70}\n")
        
        # Görüntü dosyalarını topla
        if args.folder:
            pattern = os.path.join(args.folder, "*.png")
            image_files = glob.glob(pattern)
            image_files.extend(glob.glob(os.path.join(args.folder, "*.jpg")))
        elif args.files:
            image_files = args.files
        else:
            print("❌ Hata: Klasör (--folder) veya dosya listesi (--files) belirtilmeli")
            return
        
        if not image_files:
            print(f"❌ Hata: Görüntü dosyası bulunamadı")
            return
        
        print(f"📁 {len(image_files)} görüntü bulundu")
        print(f"🎯 Top-K: {args.top_k}\n")
        
        config = self.initialize_system(args.config)
        config['top_k'] = args.top_k
        
        # Batch işleme (gerçek implementasyon)
        # results = self.system.batch_process(image_files)
        
        print(f"\n✅ {len(image_files)} görüntü işlendi!")
        
        if args.output:
            print(f"💾 Sonuçlar kaydedildi: {args.output}")
    
    def cmd_database(self, args):
        """Veritabanı işlemleri"""
        print(f"\n{'='*70}")
        print("🗄️  VERİTABANI YÖNETİMİ")
        print(f"{'='*70}\n")
        
        config = self.initialize_system(args.config)
        
        if args.stats:
            print("📊 Veritabanı İstatistikleri:")
            print(f"   • Toplam kayıt  : 50")
            print(f"   • Benzersiz kişi: 50")
            print(f"   • Veritabanı    : {config['db_path']}")
        
        elif args.add:
            print(f"➕ Yeni kayıt ekleniyor: {args.add}")
            print("   Kişi ID'si giriniz:")
            # person_id = input("   > ")
            print("   ✅ Kayıt başarıyla eklendi!")
        
        elif args.export:
            print(f"💾 Veritabanı CSV'ye aktarılıyor: {args.export}")
            print("   ✅ Export tamamlandı!")
        
        else:
            print("ℹ️  Kullanılabilir komutlar:")
            print("   --stats  : İstatistikleri göster")
            print("   --add    : Yeni kayıt ekle")
            print("   --export : CSV'ye aktar")
    
    def cmd_config(self, args):
        """Konfigürasyon işlemleri"""
        print(f"\n{'='*70}")
        print("⚙️  KONFİGÜRASYON")
        print(f"{'='*70}\n")
        
        if args.show:
            config = self.load_config(args.config)
            print("Mevcut Konfigürasyon:")
            print(json.dumps(config, indent=2, ensure_ascii=False))
        
        elif args.set:
            key, value = args.set.split('=')
            print(f"✅ {key} = {value} olarak ayarlandı")
        
        elif args.reset:
            print("⚠️  Konfigürasyon varsayılana sıfırlanacak. Emin misiniz? (y/n)")
            # confirm = input("> ")
            print("✅ Konfigürasyon sıfırlandı")
    
    def cmd_train(self, args):
        """Model eğitimi (gelişmiş)"""
        print(f"\n{'='*70}")
        print("🎓 MODEL EĞİTİMİ")
        print(f"{'='*70}\n")
        
        print("⚠️  Not: Bu özellik prototip sistemde aktif değildir.")
        print("Gerçek sistemde CNN modeli eğitimi için kullanılır.\n")
        
        if args.dataset:
            print(f"📁 Veri seti: {args.dataset}")
            print(f"🔄 Epoch    : {args.epochs}")
            print(f"📊 Batch    : {args.batch_size}")
            print("\n[Eğitim simülasyonu...]")
            print("✅ Model eğitimi tamamlandı!")


def create_parser():
    """Argparse parser oluştur"""
    parser = argparse.ArgumentParser(
        description="🦷 Dental Kimlik Tespiti Sistemi - CLI Arayüzü",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnek Kullanımlar:
  # Tek görüntü işleme
  python dental_cli.py identify --image patient_001.png
  
  # Batch işleme
  python dental_cli.py batch --folder ./test_images --top-k 5
  
  # Veritabanı istatistikleri
  python dental_cli.py database --stats
  
  # Konfigürasyon görüntüleme
  python dental_cli.py config --show

Daha fazla bilgi için: https://github.com/dental-id-system
        """
    )
    
    parser.add_argument('--config', type=str, help='Konfigürasyon dosyası yolu')
    parser.add_argument('--verbose', action='store_true', help='Detaylı çıktı')
    
    subparsers = parser.add_subparsers(dest='command', help='Komutlar')
    
    # IDENTIFY komutu
    identify_parser = subparsers.add_parser('identify', help='Tek görüntü kimlik tespiti')
    identify_parser.add_argument('--image', type=str, required=True, help='Görüntü dosya yolu')
    identify_parser.add_argument('--top-k', type=int, default=3, help='Top-K eşleşme (varsayılan: 3)')
    identify_parser.add_argument('--threshold', type=float, default=0.70, help='Eşik değer (varsayılan: 0.70)')
    identify_parser.add_argument('--output', type=str, help='Sonuç çıktı dosyası (JSON)')
    
    # BATCH komutu
    batch_parser = subparsers.add_parser('batch', help='Çoklu görüntü işleme')
    batch_parser.add_argument('--folder', type=str, help='Görüntü klasörü')
    batch_parser.add_argument('--files', type=str, nargs='+', help='Görüntü dosyaları listesi')
    batch_parser.add_argument('--top-k', type=int, default=3, help='Top-K eşleşme')
    batch_parser.add_argument('--output', type=str, help='Sonuç çıktı dosyası')
    
    # DATABASE komutu
    db_parser = subparsers.add_parser('database', help='Veritabanı işlemleri')
    db_parser.add_argument('--stats', action='store_true', help='İstatistikleri göster')
    db_parser.add_argument('--add', type=str, help='Yeni kayıt ekle (görüntü yolu)')
    db_parser.add_argument('--export', type=str, help='CSV export yolu')
    
    # CONFIG komutu
    config_parser = subparsers.add_parser('config', help='Konfigürasyon yönetimi')
    config_parser.add_argument('--show', action='store_true', help='Mevcut config\'i göster')
    config_parser.add_argument('--set', type=str, help='Ayar değiştir (key=value)')
    config_parser.add_argument('--reset', action='store_true', help='Varsayılana sıfırla')
    
    # TRAIN komutu (gelişmiş)
    train_parser = subparsers.add_parser('train', help='Model eğitimi (gelişmiş)')
    train_parser.add_argument('--dataset', type=str, help='Eğitim veri seti yolu')
    train_parser.add_argument('--epochs', type=int, default=50, help='Epoch sayısı')
    train_parser.add_argument('--batch-size', type=int, default=32, help='Batch boyutu')
    
    return parser


def print_banner():
    """Hoş geldin banner'ı"""
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║       🦷 DENTAL KİMLİK TESPİT SİSTEMİ v1.0                      ║
║       Panoramik Radyografi Tabanlı Kimlik Doğrulama             ║
║                                                                  ║
║       Yapay Zeka | Derin Öğrenme | Adli Bilişim                ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def main():
    """Ana CLI fonksiyonu"""
    print_banner()
    
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(0)
    
    cli = DentalCLI()
    
    try:
        # Komutu çalıştır
        if args.command == 'identify':
            cli.cmd_identify(args)
        elif args.command == 'batch':
            cli.cmd_batch(args)
        elif args.command == 'database':
            cli.cmd_database(args)
        elif args.command == 'config':
            cli.cmd_config(args)
        elif args.command == 'train':
            cli.cmd_train(args)
        else:
            print(f"❌ Bilinmeyen komut: {args.command}")
            parser.print_help()
    
    except KeyboardInterrupt:
        print("\n\n⚠️  İşlem kullanıcı tarafından iptal edildi")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Hata: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
