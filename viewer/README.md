# Просмотр сферической панорамы

Запускайте команды из корня репозитория. Для просмотра готового PNG достаточно Node.js и npm. Проверены Node.js 25.8.2 и npm 11.11.1. Версии пакетов зафиксированы в `viewer/package-lock.json`.

```sh
(cd viewer && npm ci && npm run build)
node viewer/serve.mjs --result run-01
```

Замените `run-01` каталогом результата склейки и откройте [локальную страницу](http://127.0.0.1:48761/). По умолчанию Pannellum загрузит один PNG. В этом режиме генератор плиток не нужен.

## Плитки для большой панорамы

Просмотрщик может загружать отдельные участки сферы по мере поворота камеры. Для подготовки плиток нужны исходный PNG с соотношением сторон 2:1, программа `nona` из Hugin (проверена версия 2020.0.0.3303023aebac) и `panorama_cube_tiles`. Если генератор уже есть, пропустите сборку и передайте путь к нему последним аргументом `tiles.mjs`.

### Сборка генератора

Потребуются CMake 3.24 или новее, компилятор C++17 и OpenCV 4.12.0 с модулями `core`, `imgproc`, `imgcodecs` и поддержкой TIFF и JPEG. Для сборки OpenCV из исходников задайте [параметры модулей и кодеков](https://docs.opencv.org/4.12.0/db/d05/tutorial_config_reference.html) `-DBUILD_LIST=core,imgproc,imgcodecs -DWITH_TIFF=ON -DWITH_JPEG=ON`.

Укажите каталог с `OpenCVConfig.cmake`. Генератор собирается отдельно от основной программы.

```sh
cmake -S viewer -B build-tiles -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR=/path/to/opencv/lib/cmake/opencv4
cmake --build build-tiles --config Release --target panorama_cube_tiles --parallel 2
```

Для Make и Ninja исполняемый файл находится в `build-tiles/`. При сборке через Xcode или Visual Studio проверьте подкаталог `Release/`.

### Создание и просмотр плиток

Выберите новое имя выходного каталога. Команда откажется писать в существующий каталог, даже если он пуст.

```sh
node viewer/tiles.mjs passage.png passage-tiles /path/to/nona build-tiles/panorama_cube_tiles
```

`nona` формирует шесть граней по 2048 × 2048 пикселей. Генератор сохраняет в каталогах `1`, `2`, `3` соответственно 6, 24 и 96 файлов JPEG по 512 × 512 пикселей. В имени `3/u1_2.jpg` буква обозначает верхнюю грань куба, числа — строку и столбец с отсчётом от нуля. Файл `cubic.pto` содержит локальный путь к исходному PNG.

Для PNG шириной 3840 пикселей сохраните рядом с ним файл `scenes.json`. Пути в нём задаются относительно этого файла. Для другой ширины измените `width`.

```json
{
  "passage": {
    "label": "Passage",
    "width": 3840,
    "image": "passage.png",
    "tiles": {"directory": "passage-tiles", "size": 2048, "tileSize": 512, "levels": 3}
  }
}
```

Остановите предыдущий сервер и запустите `node viewer/serve.mjs scenes.json`. Откройте [Pannellum](http://127.0.0.1:48761/?scene=passage&tiles=1) или [Marzipano](http://127.0.0.1:48761/?scene=passage&tiles=1&engine=marzipano). Кнопка «Один PNG» возвращает обычный режим.

### Проверка в браузере

Для проверки переключения сцен добавьте в `scenes.json` вторую панораму `stowe`, как в [примере галереи](scenes.example.json). Проверьте пути и фактическую ширину обоих PNG.

Сервер читает список сцен только при запуске. После сохранения `scenes.json` остановите сервер клавишами Ctrl+C и снова выполните `node viewer/serve.mjs scenes.json`. Убедитесь, что [в списке сцен](http://127.0.0.1:48761/scenes.json) есть `passage` и `stowe`.

Оставьте сервер запущенным. Во втором терминале установите Chromium и запустите проверку. Если Chromium уже установлен, пропустите первую команду и задайте переменную `PANORAMA_BROWSER` с путём к исполняемому файлу.

```sh
(cd viewer && npx playwright install chromium)
node viewer/browser-check.mjs http://127.0.0.1:48761 outputs/viewer-check
```

При успехе в `outputs/viewer-check/browser.json` массив `failures` пуст. В `requests` записаны все запросы PNG и плиток, в `assets` — ответы сервера с кодами, в `failedRequests` — сетевые ошибки и отмены. Поле `requestId` связывает записи одного запроса. При повороте камеры браузер может отменить загрузку плитки (`cancelled: true`). Такая попытка не засчитывается как успешная загрузка. Снимки экрана рядом с журналом позволяют сверить оба полюса, переход через меридиан и детализацию при увеличении.
