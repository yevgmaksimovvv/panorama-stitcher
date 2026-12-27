<h1 align="center">Panorama Stitcher</h1>

<p align="center">
  Сборка сферических панорам из фотографий разного качества.<br>
  Проверка швов, измерение покрытия и поиск исходных кадров по карте источников.
</p>

<p align="center">
  <strong><a href="https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/Panorama-Group.pdf">Отчёт · PDF · 200 стр.</a></strong> &nbsp; / &nbsp;
  <strong><a href="https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/Panorama-Group.docx">Отчёт · Word</a></strong> &nbsp; / &nbsp;
  <strong><a href="https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/assets/readme/panoramas-360.zip">Демо 360° · ZIP · 2,8 МБ</a></strong>
</p>

<p align="center">
  <img src="docs/assets/readme/courtyard.jpg" width="32%" alt="Площадь перед университетом и каменная скульптура">
  <img src="docs/assets/readme/interior.jpg" width="32%" alt="Холл со стеклянной стеной и зоной отдыха">
  <img src="docs/assets/readme/road.jpg" width="32%" alt="Заснеженная дорога между корпусами">
</p>

<p align="center">
  <a href="#карта-проекта">Карта проекта</a> &nbsp; · &nbsp;
  <a href="#быстрый-старт">Быстрый старт</a> &nbsp; · &nbsp;
  <a href="#проверка-результата">Проверка результата</a> &nbsp; · &nbsp;
  <a href="#эксперименты">Эксперименты</a>
</p>

**Посмотреть панорамы без установки.** Распакуйте [демоархив](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/assets/readme/panoramas-360.zip) и откройте `panoramas-360.html` в браузере. Перетаскивайте изображение мышью или пальцем, меняйте масштаб колесом и переключайте три сцены в верхней панели. Интернет для просмотра не нужен.

## Карта проекта

- **[Методички к защите](docs/report/guides/)** · [Шесть индивидуальных разборов, 85 стр.](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/guides/Panorama-Guides.pdf) · [С переходами к курсовой, 285 стр.](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/guides/Panorama-Reader.pdf)
- **Отчёты.** [Общий отчёт в PDF](docs/report/Panorama-Group.pdf) · [Общий отчёт в Word](docs/report/Panorama-Group.docx) · [Шесть индивидуальных отчётов НИП в Word и PDF](docs/report/individual-practice/)
- **Примеры.** [Галерея и полноразмерные PNG](results/panoramas/) · [Параметры сцен и результаты проверки](results/panoramas/scenes.json) · [Этапы обработки в иллюстрациях](docs/RESULTS.md)
- **Алгоритмы.** [Качество снимка](src/quality.cpp) → [Совмещение кадров](src/fisheye_pipeline.cpp) → [Выбор шва](src/seam.cpp) → [Сборка сферы](src/spherical_composition.cpp) → [Измерение покрытия](src/spherical_coverage.cpp)
- **Разработка.** [Сборка и параметры запуска](docs/BUILDING.md) · [Интерфейсы C++](include/panorama/) · [Веб-просмотрщик](viewer/) · [Тесты](tests/) · [Сторонние компоненты](third_party/)
- **История проекта.** [Результаты проверок](docs/CURRENT_STATUS.md) · [Журнал изменений](CHANGELOG.md)

## Быстрый старт

### Открыть готовые сцены в полном разрешении

Понадобятся Git, Node.js и npm. Просмотрщик по умолчанию использует Pannellum. В верхней панели можно переключиться на Marzipano.

```sh
git clone https://github.com/yevgmaksimovvv/panorama-stitcher.git
cd panorama-stitcher
(cd viewer && npm ci && npm run build)
node viewer/serve.mjs results/panoramas/scenes.json
```

Откройте [127.0.0.1:48761](http://127.0.0.1:48761/). Галерея загрузит PNG размером 2048 × 1024. Для остановки сервера нажмите `Ctrl+C`.

### Собрать свою панораму

Положите в `photos/` как минимум два перекрывающихся снимка одной сцены в JPEG или PNG. Для сборки нужны компилятор C++20, CMake 3.24+, Ninja и [OpenCV 4.12.0](docs/BUILDING.md#профиль-opencv). Команды выполняются из корня проекта.

```sh
cmake --preset release -DPANORAMA_ENABLE_OPENCV_REFERENCE=ON
cmake --build --preset release --target panorama_fisheye panorama_view
build/release/panorama_fisheye --export --sphere-width 1024 run-01 photos
node viewer/serve.mjs --result run-01
```

Используйте новый каталог вывода для каждого запуска. Здесь это `run-01`. Последняя команда запускает собранный на предыдущем шаге просмотрщик. Откройте [локальную панораму](http://127.0.0.1:48761/).

<details>
<summary>Если CMake не находит OpenCV или нужен автоматический выбор модели камеры</summary>

При настройке укажите `-DOpenCV_DIR=/путь/к/каталогу`, где лежит `OpenCVConfig.cmake`. При `PANORAMA_ENABLE_OPENCV_REFERENCE=ON` для сборки `panorama_fisheye` нужна версия 4.12.0 с модулями `core`, `imgproc`, `features2d` и `calib3d`.

Для [экспериментального автоматического режима](docs/BUILDING.md#автоматический-выбор-маршрута-fisheye) нужен также OpenSSL Crypto. После сборки добавьте `--experiment-auto-fisheye` к параметрам экспорта и укажите отдельный каталог результата.

</details>

## Проверка результата

На панораме может быть видна вся сфера, хотя шов разрезает предмет. На примере ниже слева и в центре показаны проекции двух объективов. Справа видно, как после склейки обрывается ножка штатива.

![Два исходных ракурса и разрыв штатива на шве в сцене MeetingRoom](docs/assets/changelog-20261130/meetingroom-source-seam.jpg)

Начните с `run-01/result/export-report.json`. Поле `image` указывает выбранный PNG. Статус `review_required` означает, что результат нужно осмотреть. Для трёх сцен галереи этот статус сохранён.

- **Откуда взялась деталь?** Найдите исходную фотографию по карте `source-map.png` и легенде `sources.csv`. Для вставки пола проверьте также поле `floor_provenance` в отчёте экспорта.
- **Где есть пропуски?** В `export-coverage.png` записана прозрачность итогового PNG. Сверьте её с маской из поля `inferred_mask` и происхождением вставки. Достроенный участок тоже может быть непрозрачным.
- **Что осмотреть вручную?** В `export-review.png` красный цвет отмечает пробелы покрытия, зелёный — неподтверждённые переходы, синий — изменения при вставке пола.

[Описание выходных файлов и масок](docs/BUILDING.md#проверяемый-экспорт-из-папки-снимков)

## Эксперименты

Результаты ниже относятся к сериям Stowe, Passage и Louvre из [главы 6 группового отчёта](docs/report/Panorama-Group.pdf). В галерее выше показаны другие съёмки из набора FIORD.

**Какие кадры можно потерять?** В серии Stowe без снимков № 2 и 3 осталось 87,18 % сферы. Без № 2 и 4 сохранилось 95,80 %. Число пропусков одинаковое, а доступная площадь различается более чем на восемь процентных пунктов.

**Можно ли вернуть потерянный ракурс?** В 312 заданиях ни один пропущенный кадр не удалось восстановить целиком. В основной выборке из 248 заданий удалось построить 138 частичных проекций. В 13 случаях геометрию видимой части подтвердили и по оставшимся камерам, и по скрытому оригиналу.

- [Восстановление пропущенных кадров](https://github.com/yevgmaksimovvv/panorama-stitcher/tree/experiments/sphere-gap/experiments/missing-frame-lab) — отдельная экспериментальная ветка с программой и инструкцией запуска.
- [Контрольные измерения](https://github.com/yevgmaksimovvv/panorama-stitcher/tree/codex/panorama-report-evidence/results/report-evidence) — данные по качеству снимков, маскам и времени обработки.
- [Методика и результаты опытов](results/panorama-gap-theory/) — иллюстрации, измерения и примеры продолжения контуров.

---

Снимки FIORD — Ulas Gunes, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Для иллюстраций использованы ракурсы сшитых панорам в Pannellum и монтаж проекций из наборов [Building Out](https://doi.org/10.5281/zenodo.15187630), [Building In и MeetingRoom](https://doi.org/10.5281/zenodo.15181976), [Road Out](https://doi.org/10.5281/zenodo.15182335).
