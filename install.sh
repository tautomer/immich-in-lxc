#!/bin/bash

set -xeuo pipefail # Make people's life easier

# -------------------
# Check current user
# -------------------

check_user_id () {
    if [ "$EUID" -eq 0 ]; then
        echo "Error: This script should NOT be run as root."
        exit 1
    fi
}

check_user_id

# -------------------
# Create env file if it does not exists
# -------------------
SCRIPT_DIR=$PWD

create_install_env_file () {
    # Check if env file exists
    if [ ! -f $SCRIPT_DIR/.env ]; then
        # If not, create a new one based on the template
        if [ -f $SCRIPT_DIR/install.env ]; then
            cp install.env .env
            echo "New .env file created from the template, exiting"
            echo "Please review the .env before rerunning the script"
            exit 0
        else
            echo ".env.template not found, please clone the entire repo, exiting"
            exit 1
        fi
    fi
}

create_install_env_file

# -------------------
# Load environment variables from env file
# -------------------

load_environment_variables () {
    # Read the .env file into variables
    cd $SCRIPT_DIR
    set -a
    . ./.env
    set +a
}

load_environment_variables

# -------------------
# Review environment variables
# -------------------

set +x
review_install_information () {
    # Install Version
    echo $REPO_TAG
    # Install Location
    echo $INSTALL_DIR
    # Upload Location
    echo $UPLOAD_DIR
    # Cuda or CPU
    echo $isCUDA
    # npm proxy
    echo $PROXY_NPM
    # npm dist proxy (used by node-gyp)
    echo $PROXY_NPM_DIST
    # poetry proxy
    echo $PROXY_POETRY
}

review_install_information

# -------------------
# Check if node are installed
# -------------------

install_node () {
    # node.js
    if ! command -v node &> /dev/null; then
        echo "ERROR: Node.js is not installed."
        echo "Installing Node.js for current user"
        curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
        \. "$HOME/.nvm/nvm.sh"
        # use $PROXY_NPM_DIST 
        NVM_NODEJS_ORG_MIRROR=$PROXY_NPM_DIST
        nvm install --lts
        echo "Finish installing latest LTS node"
    fi

    if ! command -v pnpm &> /dev/null; then
        echo "Installing pnpm"
        npm install -g pnpm@10
    fi

    echo "npm version: {$(npm -v)}"
    echo "node version: {$(node -v)}"
    echo "pnpm version: {$(pnpm -v)}"
}

install_node

# -------------------
# Check if dependency are met
# -------------------

review_dependency () {
    # ffmpeg
    if ! command -v ffmpeg &> /dev/null; then
        echo "ERROR: ffmpeg is not installed."
        echo "Please run pre-install.sh first"
        exit 1
    fi

    # node.js
    if ! command -v node &> /dev/null; then
        echo "ERROR: Node.js is not installed."
        exit 1
    fi

    # python3
    if ! command -v python3 &> /dev/null; then
        echo "ERROR: Python is not installed."
        exit 1
    fi

    # git
    if ! command -v git &> /dev/null; then
        echo "ERROR: Git is not installed."
        exit 1
    fi

    # (Optional) Nvidia Driver
    if [ $isCUDA = true ]; then
        if ! nvidia-smi &> /dev/null; then
            echo "ERROR: Nvidia driver is not installed, and isCUDA is set to true"
            exit 1
        fi
    fi

    echo "Dependency check passed!"
}

review_dependency

set -xeuo pipefail

# -------------------
# Common variables
# -------------------

INSTALL_DIR_src=$INSTALL_DIR/source
INSTALL_DIR_app=$INSTALL_DIR/app
INSTALL_DIR_ml=$INSTALL_DIR_app/machine-learning
INSTALL_DIR_geo=$INSTALL_DIR/geodata
TMP_DIR=/tmp/$(whoami)/immich-in-lxc/
REPO_URL="https://github.com/immich-app/immich"
TAG_VERSION=${REPO_TAG#v}
MAJOR_VERSION=$(echo $TAG_VERSION | cut -d'.' -f1) # No longer used, but might worth keeping it around
MINOR_VERSION=$(echo $TAG_VERSION | cut -d'.' -f2) # No longer used, but might worth keeping it around

# The idea is that when one needs to sets up a proxy for NPM, 
# they might not have good access to GitHub
# Thus, build from source would be faster
# Add --build-from-source in npm ci is the solution if node-pre-gyp stuck at GET http https://github.com.....
# Lastly, printing out build process looks cool :)
if [ -n "$PROXY_NPM" ]; then
  isNPM_BUILD_FROM_SOURCE="true"
else
  isNPM_BUILD_FROM_SOURCE="false"
fi


# -------------------
# Clean previous build
# -------------------

clean_previous_build () {
    rm -rf $INSTALL_DIR_app
}

clean_previous_build

# -------------------
# Common variables
# -------------------

create_folders () {
    # No need to create source folder
    mkdir -p $INSTALL_DIR_app

    # Machine learning component
    mkdir -p $INSTALL_DIR_ml

    # Upload directory
    if [ ! -d "$UPLOAD_DIR" ]; then
        echo "$UPLOAD_DIR does not exists, creating one"
        mkdir -p $UPLOAD_DIR
    else
        echo "$UPLOAD_DIR already exists, skip creation"
    fi

    # GeoNames
    mkdir -p $INSTALL_DIR_geo

    # Create a temporary folder for the json files
    mkdir -p $TMP_DIR
}

create_folders

# -------------------
# Clone the main repo
# -------------------

clone_the_repo () {
    if [ ! -d "$INSTALL_DIR_src" ]; then
        git clone "$REPO_URL" "$INSTALL_DIR_src"
        cd $INSTALL_DIR_src
    else
        cd $INSTALL_DIR_src
        # REMOVE all the change one made to source repo, which is sth not supposed to happen
        git reset --hard main
        # In case one is not on the branch
        git checkout main
        # Get updates
        git pull
    fi
    # Set the install version
    git checkout $REPO_TAG
}

clone_the_repo

# -------------------
# Install immich-web-server
# -------------------

# Immich 4.0+ has a workspace package backed by a Rust N-API addon. Build
# it before the server, using the same pinned tools as upstream's Dockerfile.
build_immich_native_core () {
    local native_dir="$INSTALL_DIR_src/native/crates/native_core_node"
    [ -f "$native_dir/package.json" ] || return 0

    local mise_line mise_version mise_bin
    mise_line=$(grep -im1 'ghcr.io/jdx/mise:' "$INSTALL_DIR_src/server/Dockerfile")
    mise_version=${mise_line#*jdx/mise:}
    mise_version=${mise_version%%@*}
    mise_version=${mise_version%% *}
    if [[ ! "$mise_version" =~ ^[0-9][a-zA-Z0-9._-]*$ ]]; then
        echo "ERROR: Cannot determine the upstream mise version" >&2
        return 1
    fi
    mise_bin="${TMP_DIR%/}/mise"
    curl -fsSL --retry 3 -o "$mise_bin" \
        "https://github.com/jdx/mise/releases/download/v${mise_version}/mise-v${mise_version}-linux-x64"
    chmod +x "$mise_bin"

    (
        export MISE_YES=1 MISE_TRUSTED_CONFIG_PATHS="$INSTALL_DIR_src"
        # Upstream defaults to its dev environment, which expects conda
        # libvips and other libraries instead of our system-built libraries.
        export MISE_ENV=immich-in-lxc
        export MISE_EXEC_AUTO_INSTALL=0 MISE_DISABLE_TOOLS="node,pnpm"
        export PATH="$(dirname "$mise_bin"):$PATH"
        cd "$INSTALL_DIR_src/native"
        "$mise_bin" install --locked rust conda:nasm
        "$mise_bin" exec rust conda:nasm -- pnpm --filter @immich/native-core build
    )
    test -s "$native_dir/dist/index.js"
    test -s "$native_dir/dist/index.d.ts"
}

install_immich_web_server_pnpm () {
    cd $INSTALL_DIR_src

    # Set mirror for pnpm (if needed)
    if [ ! -z "${PROXY_NPM}" ]; then
        pnpm config set registry=$PROXY_NPM
    fi

    rm -r $INSTALL_DIR_app 
    
    # Install dependencies. Sharp is rebuilt only after deployment so the
    # packaged runtime cannot fall back to its optional prebuilt libvips bundle.
    pnpm install --frozen-lockfile
    build_immich_native_core

    # Newer immich releases (3.0+) split out the @immich/plugin-sdk workspace
    # package, which the server imports and must be built first. plugin-sdk
    # itself depends on @immich/sdk, so build all three together and let pnpm
    # resolve the order (matches upstream server/Dockerfile). Older tags don't
    # have plugin-sdk, so only add the filter when the package exists.
    cd $INSTALL_DIR_src/server
    if [ -d ../packages/plugin-sdk ]; then
        pnpm --filter @immich/sdk --filter @immich/plugin-sdk --filter immich build
    else
        pnpm --filter immich build
    fi
    # Older releases use Sharp; 4.0+ uses the native-core addon instead.
    # Keep optional prebuilt libraries out of the deployed runtime.
    pnpm --filter immich --prod --no-optional deploy $INSTALL_DIR_app
    if [ -d "$INSTALL_DIR_app/node_modules/sharp" ]; then
        SHARP_FORCE_GLOBAL_LIBVIPS=true pnpm --config.verify-deps-before-run=false --dir "$INSTALL_DIR_app/node_modules/sharp" exec npm run build
    elif [ ! -f "$INSTALL_DIR_src/native/crates/native_core_node/package.json" ]; then
        echo "ERROR: Sharp is missing from the deployed server" >&2
        return 1
    fi

    cd $INSTALL_DIR_src
    pnpm --filter @immich/sdk --filter immich-web build

    # Build and deploy the CLI.
    pnpm --filter @immich/cli --prod --no-optional deploy $INSTALL_DIR_app/cli

    ln -s ../cli/bin/immich $INSTALL_DIR_app/bin/immich

    # Copy the built Web UI to the target directory.
    cp -a web/build $INSTALL_DIR_app/www

    # Copy remaining assets.
    cp -a LICENSE $INSTALL_DIR_app/
    cp -a i18n $INSTALL_DIR/
    cp -a server/bin/get-cpus.sh server/bin/start.sh $INSTALL_DIR_app/

    # Unset mirror for pnpm (if it was set)
    if [ ! -z "${PROXY_NPM}" ]; then
        pnpm config delete registry
    fi
}


install_immich_web_server () {
    cd $INSTALL_DIR_src

    # Set mirror for npm
    if [ ! -z "${PROXY_NPM}" ]; then
        npm config set registry=$PROXY_NPM
    fi
    # Set mirror for npm dist
    if [ ! -z "${PROXY_NPM_DIST}" ]; then
        export npm_config_dist_url=$PROXY_NPM_DIST
    fi
    # Set npm args
    if $isNPM_BUILD_FROM_SOURCE; then
        npm_args="--build-from-source --verbose --foreground-script"
    else
        npm_args=""
    fi

    # This solves fallback-to-build issue with bcrypt and utimes
    npm install -g node-gyp @mapbox/node-pre-gyp
    # Solve audit stuck by skipping it, [Additional info](https://overreacted.io/npm-audit-broken-by-design/)
    # npm config set audit false
    # Install immich cli
    npm i -g @immich/cli

    cd server
    npm ci $npm_args # --cpu x64 --os linux
    # From immich-app/server/Dockerfile line 7
    rm -rf $INSTALL_DIR_app/node_modules/@img/sharp-libvips*
    rm -rf $INSTALL_DIR_app/node_modules/@img/sharp-linuxmusl-x64
    # Install non-trivial dependency
    npm i exiftool-vendored.pl
    npm run build
    npm prune --omit=dev --omit=optional
    cd ..

    cd open-api/typescript-sdk
    npm ci $npm_args # --cpu x64 --os linux
    npm run build
    cd ../..

    cd web
    npm ci $npm_args # --cpu x64 --os linux
    npm run build
    cd ..

    # Unset mirror for npm
    if [ ! -z "${PROXY_NPM}" ]; then
        npm config delete registry
    fi

    cp -a server/node_modules server/dist server/bin $INSTALL_DIR_app/
    cp -a web/build $INSTALL_DIR_app/www
    cp -a server/resources server/package.json server/package-lock.json $INSTALL_DIR_app/
    cp -a server/bin/get-cpus.sh server/bin/start.sh $INSTALL_DIR_app/
    cp -a LICENSE $INSTALL_DIR_app/
    cp -a i18n $INSTALL_DIR/
    cp -a open-api/typescript-sdk $INSTALL_DIR_app/
    cd ..
}

install_immich_web_server_pnpm

# -------------------
# Build and install plugins with mise (2.3.0+)
# -------------------

install_plugins_with_mise () {
    # Check if version >= 2.3.0
    if [ "$MAJOR_VERSION" -lt 2 ] || ([ "$MAJOR_VERSION" -eq 2 ] && [ "$MINOR_VERSION" -lt 3 ]); then
        echo "Immich version $REPO_TAG < 2.3.0, skipping plugin installation and mise"
        return 0
    fi

    # Fetch the Dockerfile from the repo to get mise version
    DOCKERFILE_URL="https://raw.githubusercontent.com/immich-app/immich/refs/tags/$REPO_TAG/server/Dockerfile"
    DOCKERFILE_CONTENT=$(curl -s "$DOCKERFILE_URL")
    
    # Find the mise installation line and extract the URL
    MISE_LINE=$(echo "$DOCKERFILE_CONTENT" | grep -i "ghcr.io/jdx/mise" | head -n1)

    # Extract the version tag 
    MISE_VERSION=$(echo "$MISE_LINE" | grep -oP 'jdx/mise:\K[^@]+' | head -n1)
    
    # Download mise binary to /tmp
    MISE_URL="https://github.com/jdx/mise/releases/download/v$MISE_VERSION/mise-v$MISE_VERSION-linux-x64"
    MISE_BIN="/tmp/mise"
    
    echo "Downloading mise from $MISE_URL"
    if ! curl -fL -o "$MISE_BIN" "$MISE_URL"; then
        echo "Failed to download mise from $MISE_URL"
        return 1
    fi

    # Make it executable
    chmod +x "$MISE_BIN"

    echo "Successfully downloaded mise to $MISE_BIN"

    cd $INSTALL_DIR_src

    echo "Building plugins with mise"

    export MISE_YES=1

    # The plugin layout changed in immich 3.0: the old top-level plugins/
    # directory became packages/plugin-core/, the mise config moved to the
    # repo root, and the build task is now the monorepo task //:plugins.
    # The server expects the built core plugin under
    # $INSTALL_DIR_app/plugins/immich-plugin-core/ (see config.repository.ts).
    if [ -d "$INSTALL_DIR_src/packages/plugin-core" ]; then
        # New (3.0+) layout
        export MISE_TRUSTED_CONFIG_PATHS="$INSTALL_DIR_src"
        # mise's node/npm shims re-exec `mise` by name, so it must be on PATH
        # (the binary lives at $MISE_BIN, e.g. /tmp/mise).
        export PATH="$(dirname "$MISE_BIN"):$PATH"
        # Running //:plugins from the repo root would otherwise provision the
        # whole monorepo toolchain (java, opentofu, ffmpeg, oazapfts, flutter,
        # ...). None of those are needed to build the core plugin.
        export MISE_DISABLE_TOOLS="java,opentofu,terragrunt,flutter,npm:oazapfts,github:jellyfin/jellyfin-ffmpeg"
        cd $INSTALL_DIR_src
        "$MISE_BIN" //:plugins

        mkdir -p $INSTALL_DIR_app/plugins/immich-plugin-core
        cp -a packages/plugin-core/dist $INSTALL_DIR_app/plugins/immich-plugin-core/
        cp packages/plugin-core/manifest.json $INSTALL_DIR_app/plugins/immich-plugin-core/
    else
        # Old (pre-3.0) layout
        export MISE_TRUSTED_CONFIG_PATHS="$INSTALL_DIR_src"
        cd $INSTALL_DIR_src/plugins
        "$MISE_BIN" run build
        cd $INSTALL_DIR_src

        mkdir -p $INSTALL_DIR_app/corePlugin
        cp -a plugins/dist $INSTALL_DIR_app/corePlugin/
        cp plugins/manifest.json $INSTALL_DIR_app/corePlugin/
    fi

    echo "Successfully built and installed plugins"
}

install_plugins_with_mise

# -------------------
# Generate build-lock
# -------------------

generate_build_lock () {
    # So that immich would not complain
    cd $SCRIPT_DIR

    cd base-images/server/

    # From base-images/server/Dockerfile line 110
    jq -s '.' packages/*.json > $TMP_DIR/packages.json
    jq -s '.' sources/*.json > $TMP_DIR/sources.json
    jq -n \
        --slurpfile sources $TMP_DIR/sources.json \
        --slurpfile packages $TMP_DIR/packages.json \
        '{sources: $sources[0], packages: $packages[0]}' \
        > $INSTALL_DIR_app/build-lock.json
}

generate_build_lock

# -------------------
# Install Immich-machine-learning
# -------------------

install_immich_machine_learning () {
    cd "$INSTALL_DIR_src/machine-learning"

    # Preserve the legacy 3.11 runtime before Immich 3.3. For 3.3+, use
    # Ubuntu 24.04's 3.12 and upstream uv sources, without system symlink edits.
    local ml_python_version
    ml_python_version=$(bash "$SCRIPT_DIR/python-version.sh" "$REPO_TAG")
    ML_PYTHON=${ML_PYTHON:-python$ml_python_version}
    if [ "$ml_python_version" = 3.12 ] && [ ! -f uv.lock ]; then
        echo "ERROR: Immich $REPO_TAG requires its upstream ML uv.lock."
        exit 1
    fi
    if ! command -v "$ML_PYTHON" &> /dev/null; then
        echo "ERROR: $ML_PYTHON is not installed (including its venv module)."
        exit 1
    fi
    "$ML_PYTHON" -m venv "$INSTALL_DIR_ml/venv"
    (
    . "$INSTALL_DIR_ml/venv/bin/activate"

    if [ "$ml_python_version" = 3.12 ]; then
        # Use the same uv version as the upstream ML Dockerfile. Keep the
        # upstream lock and source overrides rather than resolving in Poetry.
        python -m pip install 'uv==0.8.15' -i "${PROXY_POETRY:-https://pypi.org/simple/}"
        case "$isCUDA" in
            true) ml_extra=cuda ;;
            openvino|rocm) ml_extra=$isCUDA ;;
            *) ml_extra=cpu ;;
        esac
        uv sync --frozen --active --python "$VIRTUAL_ENV/bin/python" \
            --no-dev --no-editable --no-install-project --link-mode copy --no-python-downloads \
            --extra "$ml_extra" \
            --default-index "${PROXY_POETRY:-https://pypi.org/simple/}"

        # Published OpenVINO wheels may mark this extension's stack executable,
        # which newer glibc refuses to load (also fixed by community-scripts).
        if [ "$ml_extra" = openvino ]; then
            find "$VIRTUAL_ENV" -name 'onnxruntime_pybind11_state*.so' \
                -exec patchelf --clear-execstack {} +
        fi
    else
        # Use pypi if proxy does not present
        if [ -z "${PROXY_POETRY}" ]; then
            PROXY_POETRY=https://pypi.org/simple/
        fi
        pip3 install poetry -i $PROXY_POETRY

        # Set PROXY_POETRY as the primary source to download package from
        # https://python-poetry.org/docs/repositories/#primary-package-sources
        if [ ! -z "${PROXY_POETRY}" ]; then
            # langsam literally means slow
            poetry source add --priority=primary langsam $PROXY_POETRY
        fi

        # Install CUDA parts only when necessary
        if [ $isCUDA = true ]; then
            poetry install --no-root --extras cuda
        elif [ $isCUDA = "openvino" ]; then
            # Retain the 3.2 OpenVINO workaround only on the legacy path.
            if [[ "${REPO_TAG#v}" = 3.2.* ]]; then
                poetry add 'rapidocr<3.4.2'
                poetry update --lock
            fi
            poetry install --no-root --extras openvino
        elif [ $isCUDA = "rocm" ]; then
            # https://rocm.docs.amd.com/projects/radeon/en/latest/docs/install/native_linux/install-onnx.html
            pip3 install onnxruntime-rocm -f https://repo.radeon.com/rocm/manylinux/rocm-rel-6.4.1/
            # Verify installation
            python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
            # ROCm needs numpy < 2 [workaround](https://rocm.docs.amd.com/projects/radeon/en/latest/docs/install/native_linux/install-onnx.html)
            pip install "numpy<2" -i $PROXY_POETRY
        else
            poetry install --no-root --extras cpu
        fi

        # Reset the settings
        if [ ! -z "${PROXY_POETRY}" ]; then
            # Remove the source
            # https://python-poetry.org/docs/cli/#source-remove
            poetry source remove langsam
        fi
    fi
    )

    # Copy the module, including its packaged logging/Gunicorn configuration.
    cd "$INSTALL_DIR_src"
    cp -a machine-learning/ann machine-learning/immich_ml "$INSTALL_DIR_ml/"
}

install_immich_machine_learning

# -------------------
# Replace /usr/src
# -------------------

# Honestly, I do not understand what does this part of the script does.

replace_usr_src () {
    cd $INSTALL_DIR_app
    grep -Rl /usr/src | xargs -n1 sed -i -e "s@/usr/src@$INSTALL_DIR@g"
    ln -sf $INSTALL_DIR_app/resources $INSTALL_DIR/
    mkdir -p $INSTALL_DIR/cache

    sed -i -e "s@\"/cache\"@\"$INSTALL_DIR/cache\"@g" $INSTALL_DIR_ml/immich_ml/config.py

    grep -RlE "\"/build\"|'/build'" | xargs -n1 sed -i -e "s@\"/build\"@\"$INSTALL_DIR_app\"@g" -e "s@'/build'@'$INSTALL_DIR_app'@g"
}

replace_usr_src

# -------------------
# Install sharp and CLI
# -------------------

install_sharp_and_cli_pnpm () {
    cd $INSTALL_DIR_app

    # Set mirror for npm
    if [ ! -z "${PROXY_NPM}" ]; then
        pnpm config set registry=$PROXY_NPM
    fi
    # Set npm args
    if $isNPM_BUILD_FROM_SOURCE; then
        npm_args="true"
    else
        npm_args="false"
    fi

    npm_config_build_from_source=$npm_args pnpm add --force sharp

    # Unset mirror for npm
    if [ ! -z "${PROXY_NPM}" ]; then
        pnpm config delete registry
    fi
}

install_sharp_and_cli () {
    cd $INSTALL_DIR_app

    # Set mirror for npm
    if [ ! -z "${PROXY_NPM}" ]; then
        npm config set registry=$PROXY_NPM
    fi
    # Set npm args
    if $isNPM_BUILD_FROM_SOURCE; then
        npm_args="--verbose --foreground-script"
    else
        npm_args=""
    fi

    npm install --build-from-source $npm_args sharp

    # Remove sharp dependency so that it use system library


    # Unset mirror for npm
    if [ ! -z "${PROXY_NPM}" ]; then
        npm config delete registry
    fi
}

# install_sharp_and_cli

# -------------------
# Setup upload directory
# -------------------

setup_upload_folder () {
    ln -s $UPLOAD_DIR $INSTALL_DIR_app/upload
    ln -s $UPLOAD_DIR $INSTALL_DIR_ml/upload
}

setup_upload_folder

# -------------------
# Download GeoNames
# -------------------

download_geonames () {
    cd $INSTALL_DIR_geo
    if [ ! -f "cities500.zip" ] || [ ! -f "admin1CodesASCII.txt" ] || [ ! -f "admin2Codes.txt" ] || [ ! -f "ne_10m_admin_0_countries.geojson" ]; then
        echo "incomplete geodata, start downloading"
        wget -o - https://download.geonames.org/export/dump/admin1CodesASCII.txt &
        wget -o - https://download.geonames.org/export/dump/admin2Codes.txt &
        wget -o - https://download.geonames.org/export/dump/cities500.zip &
        wget -o - https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_admin_0_countries.geojson &
        wait
        unzip cities500.zip
        date --iso-8601=seconds | tr -d "\n" > geodata-date.txt
    else
        echo "geodata exists, skip downloading"
    fi

    # Immich 3.3 resolves country names from GeoNames, including cached installs.
    if [ ! -s countryInfo.txt ]; then
        wget -O countryInfo.txt.tmp https://download.geonames.org/export/dump/countryInfo.txt || return
        mv countryInfo.txt.tmp countryInfo.txt
    fi

    cd $INSTALL_DIR
    # Link the folder
    ln -s $INSTALL_DIR_geo $INSTALL_DIR_app/
}

download_geonames

# -------------------
# Create custom start.sh script
# -------------------

create_custom_start_script () {
    # Immich web and microservices
    cat <<EOF > $INSTALL_DIR_app/start.sh
#!/bin/bash

export NVM_DIR="$HOME/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"

set -a
. $INSTALL_DIR/runtime.env
set +a

cd $INSTALL_DIR_app
exec node $INSTALL_DIR_app/dist/main "\$@"
EOF

    # Machine learning
    cat <<EOF > $INSTALL_DIR_ml/start.sh
#!/bin/bash

set -a
. $INSTALL_DIR/runtime.env
set +a

cd $INSTALL_DIR_ml
. venv/bin/activate

# Preserve the native install's bind settings; upstream's module owns the
# Gunicorn options and the paths to its packaged configuration files.
export IMMICH_HOST="\${MACHINE_LEARNING_HOST:-\${IMMICH_HOST:-127.0.0.1}}"
export IMMICH_PORT="\${MACHINE_LEARNING_PORT:-\${IMMICH_PORT:-3003}}"
exec python -m immich_ml
EOF

    chmod 775 $INSTALL_DIR_ml/start.sh
}

create_custom_start_script

# -------------------
# Create runtime environment file
# -------------------

create_runtime_env_file () {
    cd $INSTALL_DIR
    # Check if env file exists
    if [ ! -f runtime.env ]; then
        # If not, create a new one based on the template
        if [ -f $SCRIPT_DIR/runtime.env ]; then
            cp $SCRIPT_DIR/runtime.env runtime.env
            echo "New runtime.env file created from the template, exiting"
        else
            echo "runtime.env not found, please clone the entire repo, exiting"
            exit 1
        fi
    fi
}

create_runtime_env_file

echo "----------------------------------------------------------------"
echo "Done. Please install the systemd services to start using Immich."
echo "----------------------------------------------------------------"
