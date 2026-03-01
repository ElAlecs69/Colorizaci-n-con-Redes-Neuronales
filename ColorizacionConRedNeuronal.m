clc;
clear;
close all;

% --- Cargar imagen en escala de grises ---
imagen_bn = imread('imagen_bn.jpg'); % Imagen en blanco y negro
imagen_bn_resized = imresize(imagen_bn, [256, 256]); % Redimensionar

% --- Asegurar que la imagen tenga 3 canales para rgb2lab ---
if size(imagen_bn_resized, 3) == 1
    imagen_bn_rgb = cat(3, imagen_bn_resized, imagen_bn_resized, imagen_bn_resized); % Convertir a RGB falso
else
    imagen_bn_rgb = imagen_bn_resized;
end

imagen_bn_rgb = im2double(imagen_bn_rgb); % Normalizar valores a [0,1]

% --- Convertir a LAB ---
imagen_lab = rgb2lab(imagen_bn_rgb); % Espacio de color LAB
L = imagen_lab(:,:,1) / 100; % Normalizar L en rango [0,1]

% --- Preparar imagen para red neuronal ---
L_input = imresize(L, [256 256]); % Redimensionar si es necesario
L_input = repmat(L_input, [1 1 3]); % Convertir a 3 canales
L_input = im2single(L_input); % Convertir a formato adecuado para red neuronal

% --- Cargar red preentrenada U-Net para colorización ---
net = load('colorizationNetworkUNet.mat'); % Debes descargarla (ajustar si ya la tienes)

% --- Predecir canales A y B ---
A_B_predicho = predict(net, L_input); % Generar colorización
A_B_predicho = imresize(A_B_predicho, [256 256]) * 128; % Ajustar tamaño y escala

% --- Combinar canales LAB y convertir a RGB ---
imagen_lab(:,:,2:3) = A_B_predicho; % Insertar canales de color
imagen_colorizada = lab2rgb(imagen_lab); % Convertir de LAB a RGB

% --- Mostrar resultados ---
figure;
subplot(1,2,1);
imshow(imagen_bn_resized);
title('Imagen en blanco y negro');

subplot(1,2,2);
imshow(imagen_colorizada);
title('Imagen colorizada con U-Net');
