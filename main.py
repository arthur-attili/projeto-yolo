import cv2
import numpy as np
from ultralytics import YOLO
import time
import os

class DetectorObjetos:
    def __init__(self, modelo_path='yolov8n.pt'):
        print("Inicializando YOLO")

        self.modelo = YOLO(modelo_path)
        print("Modelo carregado!")

        self.classes = [
            'pessoa', 'bicicleta', 'carro', 'moto', 'avião', 'ônibus', 
            'trem', 'caminhão', 'barco', 'semáforo', 'hidrante', 'placa de pare'
        ]

        np.random.seed(42)
        self.cores = np.random.randint(0, 255, size=(len(self.classes), 3))

    def processar_imagem(self, caminho_imagem):
        print(f"Processando: {caminho_imagem}")

        if not os.path.exists(caminho_imagem):
            print("Arquivo não encontrado")
            return None
        imagem = cv2.imread(caminho_imagem)

        for resultado in resultados:
            caixas = resultado.boxes.xyxy.cpu().numpy()
            confiancas = resultado.boxes.conf.cpu().numpy()
            classes_ids = resultado.boxes.cls.cpu().numpy().astype(int)

            for caixa, confianca, classes_id in zip(caixas, confiancas, classes_ids):
                if confianca > 0.5:
                    x1, y1, x2, y2 = map(int, caixa)

                    cor = self.cores[classe_id].tolist()

                    cv2.rectangle(imagem, (x1, y1), (x2, y2), cor, 2)

                    label = f"{self.classes[classe_id]}: {confianca:.2f}"

                    (largura_texto, altura_texto), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                    )

                    cv2.rectangle(
                        imagem, (x1, y1 - altura_texto - 10),
                        (x1 + largura_texto, y1),
                        cor,
                        -1
                    )

                    cv2.putText(
                        imagem,
                        label,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        2
                    )
        return imagem
    
def main():
        detector = DetectorObjetos()

        while True:
            print("\n" + "="*50)
            print('MENU - DETECTOR DE OBJETOS YOLO')
            print("="*50)
            print("1. Processar Imagem")
            print("2. Usar Webcam")
            print("3. Sair")
            print("="*50)

            opcao = input("Escolha uma opção (1 - 3): ").strip()

            if opcao == "1":
                caminho = input("Digite o caminho da imagem: ").strip()

                resultado = detector.processar_imagem(caminho)

                if resultado is not None:
                    cv2.imshow('Resultado - Detecção YOLO', resultado)
                    print("Pressione qualquer tecla para fechar")
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()

                    salvar = input("Salvar resultado? (s/n): ").strip().lower()
                    if salvar == 's':
                        cv2.imwrite('resultado_deteccao.jpg', resultado)
                        print("Imagem salva como 'resultado_deteccao.jpg'")

            elif opcao == "2":
                print("Iniciando Webcam (pressione 'q' para sair)")

                cap = cv2.VideoCapture(0)

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    resultados = detector.modelo(frame)
                    frame_com_deteccoes = resultados[0].plot()

                    cv2.imshow('Webcam - Detecção YOLO', frame_com_deteccoes)

                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                cap.release()
                cv2.destroyAllWindows()

            elif opcao == "3":
                print("Saindo")
                break

            else:
                print("Opção Inválida")
    
if __name__ == "__main__":
    main()