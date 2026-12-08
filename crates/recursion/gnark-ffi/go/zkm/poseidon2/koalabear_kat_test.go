package poseidon2

import (
	"testing"

	"github.com/ProjectZKM/zkm-recursion-gnark/zkm/koalabear"
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/test"
)

type koalaBearKatCircuit struct {
	Input          [KOALABEAR_WIDTH]koalabear.Variable `gnark:",public"`
	ExpectedOutput [KOALABEAR_WIDTH]koalabear.Variable `gnark:",public"`
}

func (c *koalaBearKatCircuit) Define(api frontend.API) error {
	chip := NewKoalaBearChip(api)
	fieldApi := koalabear.NewChip(api)
	zero := koalabear.NewF("0")
	state := [KOALABEAR_WIDTH]koalabear.Variable{}
	for i := 0; i < KOALABEAR_WIDTH; i++ {
		state[i] = fieldApi.AddF(c.Input[i], zero)
	}
	chip.PermuteMut(&state)
	for i := 0; i < KOALABEAR_WIDTH; i++ {
		fieldApi.AssertIsEqualF(c.ExpectedOutput[i], state[i])
	}
	return nil
}

// The known answers of zkm_primitives' poseidon2_kat (Plonky3's Python reference
// permutation with the (8, 30) Grain constants): the gnark KoalaBear Poseidon2
// chip must compute the same permutation as the host and the AIRs.
func TestPoseidon2KoalaBearKnownAnswers(t *testing.T) {
	cases := []struct{ in, out []string }{
		{
			[]string{"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15"},
			[]string{"1641899840", "1231373634", "580561860", "997178538", "740310451", "656282341", "1915602958", "134333836", "2004367245", "2095272468", "1252954746", "1568674048", "600519675", "2075295688", "613519865", "2091774704"},
		},
		{
			[]string{"0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0"},
			[]string{"1188758307", "1146673987", "1383177796", "2016101600", "553375387", "518294897", "602401861", "1274055561", "2071490890", "1611587856", "932475900", "1269362747", "795610799", "762773948", "294680648", "790706678"},
		},
		{
			[]string{"2130706432", "2130706431", "2130706430", "2130706429", "2130706428", "2130706427", "2130706426", "2130706425", "2130706424", "2130706423", "2130706422", "2130706421", "2130706420", "2130706419", "2130706418", "2130706417"},
			[]string{"809608587", "1273545733", "1830114168", "73003168", "1638346785", "1295191090", "1764045252", "166731545", "355970117", "1961171726", "856873743", "1436109878", "827752712", "1526688621", "1964055505", "1045900401"},
		},
	}
	for _, c := range cases {
		var w koalaBearKatCircuit
		for i := 0; i < KOALABEAR_WIDTH; i++ {
			w.Input[i] = koalabear.NewF(c.in[i])
			w.ExpectedOutput[i] = koalabear.NewF(c.out[i])
		}
		var circuit koalaBearKatCircuit
		if err := test.IsSolved(&circuit, &w, ecc.BN254.ScalarField()); err != nil {
			t.Fatal(err)
		}
		// One wrong output element must be refused.
		w.ExpectedOutput[0] = koalabear.NewF("1")
		if test.IsSolved(&circuit, &w, ecc.BN254.ScalarField()) == nil {
			t.Fatal("a wrong output was accepted")
		}
	}
}
