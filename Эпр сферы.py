import numpy as np
import matplotlib.pyplot as plt
import toml
from scipy.special import spherical_jn, spherical_yn
import xml.etree.ElementTree as ET
from xml.dom import minidom


def load_config(filename): #загрузка файла
    with open(filename, 'r') as f:
        data = toml.load(f)
    return data

def h_n(n, x):#рассчеты
    if x <= 0:
        return np.inf + 1j * np.inf
    jn = spherical_jn(n, x)
    yn = spherical_yn(n, x)
    return jn + 1j * yn

def compute_a_b(n, k, r):
    kr = k * r
    if kr <= 0:
        return 0.0 + 0.0j, 0.0 + 0.0j

    j_n_minus_1 = spherical_jn(n - 1, kr)
    j_n = spherical_jn(n, kr)

    h_n_minus_1 = h_n(n - 1, kr)
    h_n_val = h_n(n, kr)

    if np.isnan(h_n_val) or np.isinf(h_n_val) or h_n_val == 0:
        a_n = 0.0 + 0.0j
    else:
        a_n = j_n / h_n_val

    numerator = kr * j_n_minus_1 - n * j_n
    denominator = kr * h_n_minus_1 - n * h_n_val

    if np.isnan(denominator) or np.isinf(denominator) or denominator == 0:
        b_n = 0.0 + 0.0j
    else:
        b_n = numerator / denominator

    return a_n, b_n

def compute_sigma(freqs, D, max_terms=100): #вычисление ЭПР
    c = 3e8  
    r = D / 2
    sigma_list = []
    lambda_list = []

    for f in freqs:
        k = 2 * np.pi * f / c
        lambda_ = c / f
        lambda_list.append(lambda_)

        kr = k * r
        n_max = min(max_terms, int(np.ceil(kr + 10)))
        if n_max < 1:
            n_max = 1

        total_sum = 0.0 + 0.0j
        for n in range(1, n_max + 1):
            a_n, b_n = compute_a_b(n, k, r)
            term = ((-1) ** n) * (n + 0.5) * (b_n - a_n)
            total_sum += term

        sigma = (lambda_ ** 2 / np.pi) * (abs(total_sum) ** 2)
        sigma_list.append(sigma if np.isfinite(sigma) else 0.0)

    return sigma_list, lambda_list

def save_to_xml(freqs, lambdas, rcs, filename="rcs_results.xml"): #cохранение xml
    root = ET.Element("data")

    freq_elem = ET.SubElement(root, "frequencydata")
    for f in freqs:
        f_elem = ET.SubElement(freq_elem, "f")
        f_elem.text = f"{f:.12e}"

    lambda_elem = ET.SubElement(root, "lambdadata")
    for lam in lambdas:
        lam_elem = ET.SubElement(lambda_elem, "lambda")
        lam_elem.text = f"{lam:.12e}"

    rcs_elem = ET.SubElement(root, "rcsdata")
    for val in rcs:
        rcs_val = ET.SubElement(rcs_elem, "rcs")
        rcs_val.text = f"{val:.12e}"

    rough_string = ET.tostring(root, encoding='unicode')
    reparsed = minidom.parseString(rough_string)
    pretty_xml = reparsed.toprettyxml(indent="    ")
    lines = pretty_xml.splitlines()
    lines[0] = '<?xml version="1.1" encoding="UTF-8" ?>'
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines[1:]))


if __name__ == "__main__":
    config = load_config('task_rcs_02.toml') #выбор варианта
    variant = config['variant_4']
    D = float(variant['D'])
    
    # Диапазон: 0 ГГц — 10 ГГц (расчёты от 1 МГц)
    f_min_calc = 1e6      # 1 МГц 
    f_max = 10e9          # 10 ГГц
    num_points = 500

    freqs = np.linspace(f_min_calc, f_max, num_points)  #линейная шкала графика
    sigma_values, lambda_values = compute_sigma(freqs, D)

    # Построение обычного графика
    plt.figure(figsize=(10, 6))
    plt.plot(freqs / 1e9, sigma_values, label='σ', color='b')
    plt.xlabel('Частота (ГГц)')
    plt.ylabel('RCS (м²)')
    plt.title('RCS vs Frequency (Вариант 4)')
    plt.grid(True, which="both", ls="--")
    plt.legend()
    plt.xlim(-0.2, 10)  # отображаем от -0.2 до 10 ГГц
    plt.tight_layout()
    plt.show()

    # Сохраняем результаты в XML
    save_to_xml(freqs, lambda_values, sigma_values, "rcs_results.xml")
    print("Результаты успешно сохранены в rcs_results.xml")
