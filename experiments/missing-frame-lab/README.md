# Восстановление пропущенного кадра и опыт с производными

Экспериментальная сборка отдельно от штатной склейки. Здесь проверяются ракурсы отсутствующих кадров, замена повреждённых областей, продолжение контуров и локальная коррекция цвета у шва. В общей сборке сферы синтез выполняется отдельно, в [src/fisheye_gap](../../src/fisheye_gap/). Он не подменяет исходное покрытие.

[Теория и измерения в основной ветке](https://gitlab.mai.ru/DMItalev/pid/-/tree/main/results/panorama-gap-theory)
[Сборка и опциональный сферический маршрут](../../docs/BUILDING.md)

## Сборка

Из корня этой ветки, CMake 3.24+, Ninja, C++20, OpenCV 4.x (core, imgproc, imgcodecs, features2d, calib3d), nlohmann_json. Собирайте лабораторию и статические библиотеки из одного состояния исходников.

```sh
cmake --preset release -DPANORAMA_ENABLE_OPENCV_REFERENCE=ON
cmake --build --preset release --target panorama_core panorama_native_render panorama_codecs --parallel 3
cmake -S experiments/missing-frame-lab -B build/gap-lab -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/gap-lab --parallel 3
ctest --test-dir build/gap-lab --output-on-failure
```

Для другого каталога статических библиотек передайте `-DPANORAMA_NATIVE_BUILD=/absolute/path`. Для расчёта кривой не нужны сеть, веса или фото. Код переноса Navier–Stokes и ShiftMap собирается из [third_party/opencv-inpaint](../../third_party/opencv-inpaint/UPSTREAM.md).

## Контроль без исходных фотографий

Из `build/gap-lab`, выходные каталоги должны быть новыми:

```sh
./curved_fixture curve
./missing_frame_preview --boundary-derivatives curve fitted
./missing_frame_preview --evaluate-boundary-derivatives curve/heldout.png curve fitted
```

В `fitted/evaluation.json` смотрите MAE по маске и контурную F1 с допуском около 2 px; `heldout-comparison.jpg` содержит сравнение. Для одной параболы с 1559 скрытыми пикселями одновременно проверяются пять вариантов. Без направляющей F1 ≈ 0,168; по той же паре опор хорда даёт ≈ 0,647, Эрмит ≈ 0,337, общая парабола ≈ 1,000. Это контроль с известной формой, а не средняя точность для фото. Тест CTest физически убирает эталон из каталога перед вызовом оценивателя контура.

## Настоящий снимок

Вход `stowe-36.json` — пример для шести боковых позиций и дополнительных ракурсов. Рядом с копией манифеста создайте `surviving/` только с перечисленными в нём файлами из [эксперимента Джона Хоутона](https://www.johnhpanos.com/ptgvpt_V11.htm). JPEG № 3 и 6 не должны попадать в рабочую папку. Ниже `lab` — абсолютный путь к build/gap-lab, `caseDir` — к манифесту и surviving, `testPhoto` — к отдельному исходному StoweLib06.jpg для постановки контролируемой маски.

```sh
"$lab/missing_frame_lab" --recover-auto "$caseDir/stowe-36.json" recovery
"$lab/missing_frame_preview" --recovered recovery 6 recovered-preview
"$lab/missing_frame_preview" --prepare-controls "$testPhoto" recovery/target-domain.png controls
name=short-window-edge
"$lab/missing_frame_preview" --fixture "controls/$name" recovery/reconstruction.json masked
"$lab/missing_frame_preview" --boundary-derivatives masked predicted
"$lab/missing_frame_preview" --evaluate-boundary-derivatives controls/heldout.png masked predicted
```

Папка `recovery` получена без скрытых кадров. Пробы `short-window-edge`, `small-texture` и `crossing-edge` — отдельная задача: известный снимок маскируют для численного сравнения методов на одинаковом участке. В `predicted` попадает гипотеза, не оригинал. Для контроля повреждений в режиме `--repair-auto` входом служит снимок с дефектом. Состояния подозрения на смаз и конфликта не разрешают замену RGB.

## Цвет на швах

`gallery_seam` работает только с отдельной демонстрационной сеткой 4096 × 2048. Вход: мастер BGR, PNG покрытия и новый префикс выходов. В PNG покрытия красный и зелёный каналы кодируют младшие и старшие биты полей камер, синий — индекс владельца плюс один (ноль для вставки). Если к набору добавлен направленный вверх донор, передайте также итоговую карту источников 1024 × 512 с владельцем в зелёном канале и текстовый список осей камер r02 r12 r22. В остальных случаях карта покрытия должна соответствовать выбранным источникам.

Пример: `gallery_seam master.png footprints.png preview`. Вывод: `preview-smooth.png` и `preview-delta.png` (128 соответствует нулевой поправке). Инструмент проверяет декодированные PNG и печатает статистику в JSON. Не запускайте его на произвольной фотографии без согласованной карты происхождения.
