//go:build !windows && !linux

package processcontrol

func watchTurn(string, func(turnRecord)) (func(), error) {
	return func() {}, nil
}
