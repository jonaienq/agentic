_cjq() {
    local cur prev opts
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    opts="-c --compact-output -r --raw-output -j --join-output --raw-output0 -R --raw-input -s --slurp -n --null-input --stream --jsonc -i --inplace -q --quiet -S --sort-keys -e --exit-status -C --color-output -M --monochrome-output --tab --indent --unbuffered --threads -f --from-file --arg --argjson --slurpfile --rawfile --args --jsonargs -V --version -h --help"

    case "$prev" in
        -f|--from-file|--slurpfile|--rawfile)
            COMPREPLY=( $(compgen -f -- "$cur") )
            return 0
            ;;
        --indent)
            COMPREPLY=( $(compgen -W "0 1 2 4 8" -- "$cur") )
            return 0
            ;;
    esac

    if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W "$opts" -- "$cur") )
    else
        COMPREPLY=( $(compgen -f -- "$cur") )
    fi
}
complete -F _cjq cjq
