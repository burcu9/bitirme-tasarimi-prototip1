
import torch

# PyTorch kurulum bilgileri
print("PyTorch sürümü:", torch.__version__)
print("CUDA sürümü:", torch.version.cuda)

# Ekran kartı kontrolü
gpu_var = torch.cuda.is_available()

print("GPU kullanılabilir mi?:", gpu_var)

if gpu_var:

    # Ekran kartının adını yazdır
    print(
        "Ekran kartı:",
        torch.cuda.get_device_name(0)
    )

    # Ekran kartının toplam belleğini öğren
    bellek = torch.cuda.get_device_properties(0).total_memory

    print(
        "GPU belleği:",
        round(bellek / (1024 ** 3), 2),
        "GB"
    )

    # GPU üzerinde küçük bir matematiksel işlem yap
    a = torch.tensor(
        [1.0, 2.0, 3.0],
        device="cuda"
    )

    b = a * 2

    print("GPU işlem sonucu:", b)
    print("İşlem yapılan cihaz:", b.device)

    print("\nGPU testi başarılı!")

else:

    print("\nGPU kullanılamıyor.")
    print("PyTorch şu anda CPU üzerinde çalışabilir.")
