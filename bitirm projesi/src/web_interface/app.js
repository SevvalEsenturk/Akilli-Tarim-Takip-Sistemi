// ARTAR - Bitki Gereksinimleri Web App
const API_URL = 'http://localhost:8000';

// Sayfa yüklendiğinde bitki listesini al
window.addEventListener('load', async () => {
    try {
        const response = await fetch(`${API_URL}/crops`);
        const data = await response.json();

        const select = document.getElementById('cropSelect');
        data.crops.forEach(crop => {
            const option = document.createElement('option');
            option.value = crop.toLowerCase();
            option.textContent = crop.charAt(0).toUpperCase() + crop.slice(1);
            select.appendChild(option);
        });
    } catch (error) {
        document.getElementById('error').textContent = 'Hata: Bitki listesi yüklenemedi.';
        document.getElementById('error').classList.add('show');
    }
});

// Bitki seçildiğinde butonu aktifleştir
document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('cropSelect').addEventListener('change', (e) => {
        const btn = document.getElementById('showRequirementsBtn');
        btn.disabled = !e.target.value;
    });

    // Gereksinimleri göster butonu
    document.getElementById('showRequirementsBtn').addEventListener('click', async () => {
        const cropName = document.getElementById('cropSelect').value;
        if (!cropName) return;

        document.getElementById('loading').classList.add('show');
        document.getElementById('requirements').classList.remove('show');
        document.getElementById('error').classList.remove('show');

        try {
            const response = await fetch(`${API_URL}/crop-requirements/${cropName}`);
            if (!response.ok) throw new Error('API hatası');

            const data = await response.json();

            // Bitki başlığı
            document.getElementById('cropName').textContent = data.crop.toUpperCase();
            document.getElementById('sampleCount').textContent = `${data.sample_count} örnek veri analiz edildi`;

            // Koşulları göster
            const grid = document.getElementById('conditionsGrid');
            grid.innerHTML = '';

            const labels = {
                N: 'Azot (N) - mg/kg',
                P: 'Fosfor (P) - mg/kg',
                K: 'Potasyum (K) - mg/kg',
                temperature: 'Sıcaklık - °C',
                humidity: 'Nem - %',
                ph: 'pH Değeri',
                rainfall: 'Yağış - mm'
            };

            Object.entries(data.conditions).forEach(([key, values]) => {
                const card = document.createElement('div');
                card.className = 'condition-card';
                card.innerHTML = `
                    <h3>${labels[key]}</h3>
                    <div class="condition-value">${values.ideal}</div>
                    <div class="condition-range">Min: ${values.min} - Max: ${values.max}</div>
                `;
                grid.appendChild(card);
            });

            document.getElementById('requirements').classList.add('show');

        } catch (error) {
            document.getElementById('error').textContent = 'Hata: Bitki gereksinimleri alınamadı.';
            document.getElementById('error').classList.add('show');
        } finally {
            document.getElementById('loading').classList.remove('show');
        }
    });
});
