_cawk() {
    local cur prev opts
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    opts="-F -f -v -e --csv --posix -safe --safe -V --version -h --help"

    case "$prev" in
        -f)
            COMPREPLY=( $(compgen -f -- "$cur") )
            return 0
            ;;
        -F|-v)
            return 0
            ;;
    esac

    if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W "$opts" -- "$cur") )
    else
        COMPREPLY=( $(compgen -f -- "$cur") )
    fi
}
complete -F _cawk cawk
