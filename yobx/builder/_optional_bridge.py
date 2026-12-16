from ..typing import DefaultConvertOptions, GraphBuilderExtendedProtocol


class OptionalBridge(GraphBuilderExtendedProtocol):
    """Shares converter metadata and naming helpers for optional builders."""

    _unique_names: set[str]

    def __init__(self, convert_options=None):
        self._convert_options = (
            DefaultConvertOptions() if convert_options is None else convert_options
        )

    @property
    def convert_options(self):
        """Returns the converter options."""
        return self._convert_options

    def reserve_preferred_names(self, names):
        """Reserves output names, replacing empty or conflicting names."""
        outputs = []
        for name in names:
            if not name or name in self._unique_names or self.has_name(name):
                name = self.unique_name(name or "value")
            else:
                self._unique_names.add(name)
            outputs.append(name)
        return outputs

    def has_rank(self, name):
        """Returns whether the tensor rank is known."""
        return self.has_shape(name)

    def get_rank(self, name):
        """Returns the tensor rank."""
        return len(self.get_shape(name))

    def set_rank(self, name, rank):
        """Records a rank unless a shape is already known."""
        if not self.has_shape(name):
            self.set_shape(name, (None,) * rank)

    def set_type_shape_unary_op(self, name, input_name, itype=None):
        """Copies the tensor type and shape for a unary operator."""
        if itype is not None or self.has_type(input_name):
            self.set_type(name, itype if itype is not None else self.get_type(input_name))
        if self.has_shape(input_name):
            self.set_shape(name, self.get_shape(input_name), allow_zero=True)
            return True
        return False
